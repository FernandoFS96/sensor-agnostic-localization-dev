"""B1+B2 models cross-evaluated on B1, split by channel option theta (19 Nov 2026): B1 has theta 0.1 and
0.2, B1+B2 (and B2) only 0.1. Own-deployment donor (same theta), first 10 calibration points, true
sensor positions; localization MAE over all 50 points. Usage: b1_theta_split.py label=ckpt ..."""
import os, sys
import numpy as np
import torch as t
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402
dev = t.device("cuda"); n = 10
D = C.load("data/pfn10kd/hermite_distinct/processed/geometry_split", ["val", "test"], 300); own, _ = C.donors(D)
N = len(D["gid"]); X, Y, SP = D["X"].to(dev), D["Y"].to(dev), D["SP"].to(dev); th = np.asarray(D["th"])
print(f"[b1_theta_split] {N} transits, {len(set(D['gid']))} deployments, thetas {sorted(set(th.tolist()))}", flush=True)
for spec in sys.argv[1:]:
    lbl, path = spec.split("=", 1); b = C.E.load_model(path, dev); b["model"].eval(); ym, ys = b["ym"], b["ys"]
    out = np.empty(N)
    with t.no_grad():
        for a in range(0, N, 64):
            idx = t.arange(a, min(a + 64, N), device=dev); o = t.as_tensor(own[idx.cpu().numpy()], device=dev)
            cy = Y[o, :n]; cy = (cy - ym) / ys if ym is not None else cy
            mean = b["model"](X[o, :n], cy, X[idx], None, sensor_pos=SP[idx])[0]
            mean = mean * ys + ym if ym is not None else mean
            out[a:a + len(idx)] = (mean[..., :2] - Y[idx][..., :2]).norm(dim=-1).mean(1).cpu().numpy()
    s = " | ".join(f"theta {v}: {out[th == v].mean():6.2f} (median {np.median(out[th == v]):5.2f})" for v in sorted(set(th.tolist())))
    print(f"  {lbl:10s} all {out.mean():6.2f} | {s}", flush=True)
