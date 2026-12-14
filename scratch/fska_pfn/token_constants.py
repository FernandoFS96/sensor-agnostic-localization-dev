"""Typical deployment-token weight per head and block of trained softmax PFNs, for the fix_uniform_const intervention
(notes/fska_pfn/token_weight_b2_results.md, 8 Dec 2026).

For every checkpoint and fix count: the mean, over the target points of training deployments, of each context-attention
block's per-head weight on the deployment token (key 0), with the model's trained weights everywhere (no intervention),
ordinary calibration (the first n fixes of another transit of the same deployment and channel option, as
eval_calibration.py) and exact labels. Also, on the training and the validation deployments, how that weight varies:
sd of the per-pass means across passes (between_pass) and the mean sd across the target points of a pass (within_pass),
averaged over heads.

Writes the JSON read by eval_calibration.py --token-const: {checkpoint realpath: {n: {layer: [weight per head]}}},
with the variation statistics under "_stats".

    python scratch/fska_pfn/token_constants.py --ckpts <best.pt> ... --n-ctx 10 --out <dir>/token_const.json
"""
import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import torch as t

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import eval_calibration as EC                                                  # noqa: E402
import eval_suite as E                                                         # noqa: E402


def train_pool(data_dir, n_dep, seed, cap=18):
    """Training deployments as eval_calibration.load_pool items: n_dep deployments drawn with `seed`."""
    S = pickle.load(open(os.path.join(data_dir, "train_data.pkl"), "rb"))
    gids = sorted({int(s["geometry_id"]) for s in S})
    keep = set(np.random.default_rng(seed).choice(gids, size=min(n_dep, len(gids)), replace=False).tolist())
    by_gid = defaultdict(list)
    for s in S:
        g = int(s["geometry_id"])
        if g in keep and len(by_gid[g]) < cap:
            by_gid[g].append({"X": np.asarray(s["X"], np.float32), "y": np.asarray(s["y"], np.float32),
                              "sp": np.asarray(s["sensor_pos"], np.float32), "th": round(float(s["theta"]), 6),
                              "traj": int(s["traj_id"]), "pool": "train", "gid": g})
    del S
    return dict(sorted(by_gid.items()))


@t.no_grad()
def token_weights(b, pr, n_ctx, batch, dev):
    """Per block: (passes, H) per-pass mean token weight and (passes, H) within-pass sd over target points."""
    blocks = b["model"].ctx_attn
    for blk in blocks.values():
        blk.keep_weights = True
    out = {k: ([], []) for k in blocks}
    for i in range(0, len(pr), batch):
        ch = pr[i:i + batch]
        T = lambda key, j: t.tensor(np.stack([c[j][key] for c in ch]), device=dev)
        EC.predict(b, T("X", 1), T("X", 2), T("y", 2), T("sp", 1), n_ctx)
        for k, blk in blocks.items():
            a0 = blk.last["weights"][..., 0].double()                 # (B, H, P)
            out[k][0].append(a0.mean(-1).cpu())
            out[k][1].append(a0.std(-1, unbiased=False).cpu())
    for blk in blocks.values():
        blk.keep_weights = False
    return {k: (t.cat(v[0]), t.cat(v[1])) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data/pathD/hermite_distinct/processed/geometry_split"))
    ap.add_argument("--n-ctx", default="10", help="comma-separated fix counts")
    ap.add_argument("--deployments", type=int, default=400, help="training deployments drawn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    dev = "cuda" if t.cuda.is_available() else "cpu"
    tr = train_pool(A.data_dir, A.deployments, A.seed)
    pr_tr = EC.pairs(tr, 6, A.seed)
    pr_va = EC.pairs(EC.load_pool(A.data_dir, 18, "val"), 6, 0)
    print(f"[const] {len(tr)} training deployments, {len(pr_tr)} passes; validation {len(pr_va)} passes", flush=True)
    res, stats = {}, {}
    for path in A.ckpts:
        b = E.load_model(path, dev)
        key = os.path.realpath(path)
        res[key], stats[key] = {}, {}
        for n in (int(x) for x in A.n_ctx.split(",")):
            w_tr = token_weights(b, pr_tr, n, A.batch, dev)
            w_va = token_weights(b, pr_va, n, A.batch, dev)
            res[key][str(n)] = {str(int(k) + 1): w_tr[k][0].mean(0).tolist() for k in sorted(w_tr, key=int)}
            st = {}
            for k in sorted(w_tr, key=int):
                row = {}
                for name, (pm, ws) in (("train", w_tr[k]), ("val", w_va[k])):
                    row[name] = {"mean": float(pm.mean()), "between_pass_sd": float(pm.std(0).mean()),
                                 "within_pass_sd": float(ws.mean())}
                st[str(int(k) + 1)] = row
                print(f"  {os.path.basename(os.path.dirname(path))} n={n} block {int(k) + 1}: per-head constants "
                      + " ".join(f"{x:.3f}" for x in res[key][str(n)][str(int(k) + 1)])
                      + "  | " + "  ".join(f"{nm}: mean {r['mean']:.3f}, between-pass sd {r['between_pass_sd']:.3f}, "
                                          f"within-pass sd {r['within_pass_sd']:.3f}" for nm, r in row.items()),
                      flush=True)
            stats[key][str(n)] = st
    res["_stats"] = stats
    res["_meta"] = {"deployments": len(tr), "passes": len(pr_tr), "seed": A.seed, "data_dir": A.data_dir,
                    "argv": sys.argv}
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    json.dump(res, open(A.out, "w"), indent=1)
    print(f"[const] wrote {A.out}")


if __name__ == "__main__":
    main()
