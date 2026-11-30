"""Check 1 (19 Nov 2026): derive the classical method's design choices from TRAINING deployments only.
For the first and peak ranges, the error against three candidate models (horizontal range,
slant range, slant range x 1500/c) by range bin, the per-deployment bias spread, the scatter
(MAD) and the outlier rate; the Huber scale follows as 1.5 x the pooled scatter of the best model.
Usage: physics_check_train.py --data-dir <cell with train_data.pkl> (--raw <hermite_distinct> | --fixed-env c,dz)
"""
import argparse, glob, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctx_controls as C  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--raw", default=None)
ap.add_argument("--fixed-env", default=None); ap.add_argument("--max-gids", type=int, default=300)
A = ap.parse_args()
D = C.load(A.data_dir, ["train"], A.max_gids)
X = D["X"].double().numpy(); Y = D["Y"][..., :2].double().numpy(); SP = D["SP"].double().numpy(); g = D["gid"]; S = SP.shape[1]
if A.fixed_env:
    c0, d0 = (float(v) for v in A.fixed_env.split(",")); c = np.full(len(g), c0); dz = np.full(len(g), d0)
else:
    envs = {}
    for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
        envs.update(pickle.load(open(f, "rb"))["environments"])
    c = np.array([envs[i]["c"] for i in g]); dz = np.array([envs[i]["h0"] - envs[i]["hr0"] for i in g])
print(f"[physics_check_train] {A.data_dir} TRAIN pool: {len(g)} transits, {len(set(g))} deployments")
h = np.linalg.norm(Y[:, :, None] - SP[:, None, :, :2], axis=-1); sl = np.sqrt(h ** 2 + dz[:, None, None] ** 2)
bins = [0, 200, 400, 600, 800, 1000, 1500, 3000]
best = None
for name, R in (("first", X[..., :S] * 1000), ("peak", X[..., S:2 * S] * 1000)):
    for lab, ref in (("horizontal", h), ("slant", sl), ("slant*1500/c", sl * 1500 / c[:, None, None])):
        e = R - ref; med = np.median(e); mad = 1.4826 * np.median(np.abs(e - med)); out = np.mean(np.abs(e - med) > 20)
        row = []
        for a, b in zip(bins[:-1], bins[1:]):
            m = (h >= a) & (h < b)
            if m.sum() > 100:
                row.append(f"[{a},{b}) {np.median(e[m]):6.1f}/{1.4826 * np.median(np.abs(e[m] - np.median(e[m]))):4.1f}")
        pb = np.array([np.median(e[g == k]) for k in np.unique(g)])
        print(f"  {name:5s} vs {lab:13s} bias {med:6.2f} scatter {mad:5.2f} outliers>20m {out:6.2%} | per-deployment bias p5/50/95 "
              f"{np.percentile(pb, [5, 50, 95]).round(1)} | " + " ".join(row))
        if best is None or mad < best[0]:
            best = (mad, name, lab)
print(f"  smallest scatter: {best[1]} range vs {best[2]} ({best[0]:.2f} m) -> Huber scale 1.5 x scatter = {1.5 * best[0]:.2f} m")
