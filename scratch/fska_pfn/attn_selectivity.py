"""Fix selection in the target-to-calibration attention, per block (notes/fska_pfn/selection_b2_results.md, 4 Dec 2026).

For every model (label=checkpoint), on the validation deployments with ordinary calibration (the first n fixes of
another transit of the deployment, eval draw 0, as eval_calibration.py --split val), per context-attention block,
averaged over transits, heads and target points (rows with at least two valid fixes):

  w_dep        weight on the deployment token (key 0); 1 / (n + 1) if uniform
  w_dep_sd     standard deviation of that weight across the target points of a transit
  cond_ent     normalized entropy of the conditional fix weights p_j = A_j / (1 - A_0) over the valid fixes
               (1 = uniform), i.e. selectivity among fixes given that the head attends to a fix
  cond_peak    max_j p_j x valid fixes (1 = uniform)
  tv_total     total-variation distance between p (per target point) and the uniform distribution over the fixes
  tv_shared    the same for the transit mean p_bar (the selection shared by all targets of the transit)
  tv_target    mean distance between each target point's p and p_bar: target-specific selection
  frac_target  share of the squared deviation of p from uniform that varies across the transit's target points:
               sum_tj (p_tj - p_bar_j)^2 / sum_tj (p_tj - 1/n)^2 (exact decomposition)
  top_agree    fraction of target points whose most-weighted fix is the transit's most frequent one

All target points of a transit share one calibration pass (the same donor and fixes), so the variation across
them is variation driven by the target alone. The block before layer 1 queries with the learned readout before
any target record, so its target-specific terms must be zero (a sanity check); blocks 2, 5 and 6 can select per
target. Softmax weights are recomputed from the block's own projections (ContextAttention.weights); spectral and
uniform blocks keep their dense weights. Weights are not the use of the values: read with the interventions.

    python scratch/fska_pfn/attn_selectivity.py --models softmax=<best.pt> ... --out <dir>/selectivity.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch as t

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import eval_calibration as EC                                                  # noqa: E402
import eval_suite as E                                                         # noqa: E402

KEYS = ("w_dep", "w_dep_sd", "cond_ent", "cond_peak", "tv_total", "tv_shared", "tv_target", "frac_target", "top_agree")


def stats(A, pad):
    """Per-(transit, head) sums of the statistics of weights A (B, H, T, K); pad (B, K) True = not a key.
    Returns a dict of tensors (B, H) (means over the target points) and the row mask (B,) of transits with
    at least two valid fixes."""
    A = A.double()
    B, H, T, K = A.shape
    fix = (~pad[:, 1:]).double() if pad is not None else A.new_ones(B, K - 1)
    nf = fix.sum(-1)                                                           # (B,)
    ok = nf >= 2
    a0 = A[..., 0]
    p = A[..., 1:] * fix[:, None, None, :]
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-300)                          # conditional fix weights
    u = fix / nf.clamp_min(1)[:, None]                                         # uniform over the valid fixes
    nfb = nf.clamp_min(2)[:, None, None]
    ent = -t.special.xlogy(p, p).sum(-1) / nfb.log()
    peak = p.amax(-1) * nfb
    pbar = p.mean(2, keepdim=True)                                             # (B, H, 1, F)
    tv_total = 0.5 * (p - u[:, None, None, :]).abs().sum(-1)                   # (B, H, T)
    tv_shared = 0.5 * (pbar[:, :, 0] - u[:, None, :]).abs().sum(-1)            # (B, H)
    tv_target = 0.5 * (p - pbar).abs().sum(-1)
    dev_all = ((p - u[:, None, None, :]) ** 2).sum((-1, -2))
    dev_tgt = ((p - pbar) ** 2).sum((-1, -2))
    top = p.masked_fill(fix[:, None, None, :] == 0, -1).argmax(-1)             # (B, H, T)
    mode = t.mode(top, dim=-1).values
    agree = (top == mode[..., None]).double().mean(-1)
    out = {"w_dep": a0.mean(-1), "w_dep_sd": a0.std(-1, unbiased=False), "cond_ent": ent.mean(-1),
           "cond_peak": peak.mean(-1), "tv_total": tv_total.mean(-1), "tv_shared": tv_shared,
           "tv_target": tv_target.mean(-1), "frac_target": dev_tgt / dev_all.clamp_min(1e-300), "top_agree": agree}
    return out, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data/pathD/hermite_distinct/processed/geometry_split"))
    ap.add_argument("--ctx-data-dir", default=None, help="donors from this dataset (e.g. the h1 drift copy)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-ctx", type=int, default=10)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default=None)
    A = ap.parse_args()
    dev = "cuda" if t.cuda.is_available() else "cpu"
    pool = EC.load_pool(A.data_dir, 18, A.split)
    pr = EC.pairs(pool, 6, A.eval_seed)
    if A.ctx_data_dir:
        cp = EC.load_pool(A.ctx_data_dir, 18, A.split)
        pr = [(g, tg, next(it for it in cp[dn["gid"]] if it["traj"] == dn["traj"] and it["th"] == dn["th"]))
              for g, tg, dn in pr]
    print(f"[sel] {A.split}: {len(pr)} transits, {A.n_ctx} fixes, donors {A.ctx_data_dir or 'nominal'}", flush=True)
    rows = []
    for spec in A.models:
        lbl, path = spec.split("=", 1)
        b = E.load_model(path, dev)
        blocks = b["model"].ctx_attn
        acc = {k: {key: [] for key in KEYS} for k in blocks}
        for blk in blocks.values():
            blk.keep_weights = True
        pad_box = {}
        hooks = [blk.register_forward_hook(
            lambda mod, inp, out, k=k: pad_box.__setitem__(k, (mod.last["weights"], inp[2]))) for k, blk in blocks.items()]
        for i in range(0, len(pr), A.batch):
            ch = pr[i:i + A.batch]
            T = lambda key, j: t.tensor(np.stack([c[j][key] for c in ch]), device=dev)
            EC.predict(b, T("X", 1), T("X", 2), T("y", 2), T("sp", 1), A.n_ctx)
            for k, (W, pad) in pad_box.items():
                st, ok = stats(W, pad)
                for key in KEYS:
                    acc[k][key].append(st[key][ok].flatten().cpu())
        for h in hooks:
            h.remove()
        for k in sorted(acc, key=int):
            r = {"model": lbl, "block": int(k) + 1}
            r.update({key: float(t.cat(acc[k][key]).mean()) for key in KEYS})
            rows.append(r)
            print(f"  {lbl:14s} block {r['block']}: " + "  ".join(f"{key} {r[key]:.4f}" for key in KEYS), flush=True)
    if A.out:
        with open(A.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"[sel] wrote {A.out}")


if __name__ == "__main__":
    main()
