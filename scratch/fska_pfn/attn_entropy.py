"""Uniformity of the target-to-calibration attention weights per block (FSKA pilot, notes/fska_pfn, 4 Dec 2026).

For every model (label=checkpoint) on the validation deployments with ordinary calibration (first n fixes of
another transit, eval draw 0, as eval_calibration.py --split val): per context-attention block, the mean over
targets and heads of the normalized entropy of the weights over the valid keys (1 = uniform), the mean of
(max weight x valid keys) (1 = uniform), the mean weight on the deployment token (key 0; 1 / (n + 1) if uniform)
and the mean weight on the single most-attended fix. Softmax weights are recomputed by a hook with
need_weights=True; spectral blocks keep their dense weights (keep_weights). Weights do not show how the values
are used; read them with the empty-, foreign- and shuffled-context comparisons.

    python scratch/fska_pfn/attn_entropy.py --models softmax=<best.pt> fska=<best.pt> --out <dir>/attn_entropy.csv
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
from src.models.ctxreg import ContextAttention                                 # noqa: E402
from src.models.spectral_attn import weight_stats                              # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--data-dir", default=os.path.join(ROOT, "data/pathD/hermite_distinct/processed/geometry_split"))
ap.add_argument("--split", default="val")
ap.add_argument("--n-ctx", type=int, default=10)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--out", default=None)
A = ap.parse_args()
dev = "cuda" if t.cuda.is_available() else "cpu"
pr = EC.pairs(EC.load_pool(A.data_dir, 18, A.split), 6, 0)
print(f"[attn] {A.split}: {len(pr)} transits, {A.n_ctx} fixes", flush=True)
rows = []
for spec in A.models:
    lbl, path = spec.split("=", 1)
    b = E.load_model(path, dev)
    blocks = b["model"].ctx_attn
    acc = {k: [] for k in blocks}

    def hook(key):
        def f(mod, inp, out):
            q, keys, pad = inp[:3]
            if isinstance(mod, ContextAttention):
                A_ = mod.attn(mod.norm(q), keys, keys, key_padding_mask=pad, need_weights=True,
                              average_attn_weights=False)[1]
            else:
                A_ = mod.last["weights"]
            st = weight_stats(A_, pad)
            fixes = A_[..., 1:]
            acc[key].append((float(st["entropy"]), float(st["peak"]), float(A_[..., 0].mean()),
                             float(fixes.amax(-1).mean()) if fixes.size(-1) else float("nan"), A_.size(0)))
        return f
    hooks = []
    for k, blk in blocks.items():
        if not isinstance(blk, ContextAttention):
            blk.keep_weights = True
        hooks.append(blk.register_forward_hook(hook(k)))
    for i in range(0, len(pr), A.batch):
        ch = pr[i:i + A.batch]
        T = lambda key, j: t.tensor(np.stack([c[j][key] for c in ch]), device=dev)
        EC.predict(b, T("X", 1), T("X", 2), T("y", 2), T("sp", 1), A.n_ctx)
    for h in hooks:
        h.remove()
    for k in sorted(acc, key=int):
        a = np.array(acc[k]); w = a[:, 4]
        ent, peak, dep, top = (float(np.average(a[:, j], weights=w)) for j in range(4))
        rows.append({"model": lbl, "block": int(k) + 1, "entropy": ent, "peak": peak, "w_deployment": dep, "w_top_fix": top})
        print(f"  {lbl:14s} block before layer {int(k) + 1}: entropy {ent:.4f}  peak x{peak:.3f}  "
              f"deployment token {dep:.3f}  top fix {top:.3f}  (uniform: 1, 1, {1 / (A.n_ctx + 1):.3f}, {1 / (A.n_ctx + 1):.3f})",
              flush=True)
if A.out:
    with open(A.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"[attn] wrote {A.out}")
