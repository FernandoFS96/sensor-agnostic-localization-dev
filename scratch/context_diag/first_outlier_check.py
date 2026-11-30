"""First-arrival outliers on TRAINING deployments only (23 Nov 2026, notes 13.29), for the synthetic pilot's
generator: residual r = first range - (s * slant - 6.6) (the model of physics_check_train.py), outliers |r| > 20 m.
Rate, signed size, dependence on horizontal range, clustering (along the transit for one sensor, across sensors at
one point). Also saves both kinds of outlier residuals and their rates by horizontal-range bin (training only) for the
generator (pilot_geom.py --outliers): --save <npz>.
Usage: first_outlier_check.py --data-dir <train cell> (--raw <hermite_distinct> | --fixed-env c,dz) [--save f]"""
import argparse, glob, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctx_controls as C  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--raw", default=None)
ap.add_argument("--fixed-env", default=None); ap.add_argument("--max-gids", type=int, default=1000); ap.add_argument("--save", default=None)
A = ap.parse_args()
D = C.load(A.data_dir, ["train"], A.max_gids)
X = D["X"].double().numpy(); Y = D["Y"][..., :2].double().numpy(); SP = D["SP"].double().numpy(); g = np.asarray(D["gid"]); S = SP.shape[1]
if A.fixed_env:
    c0, d0 = (float(v) for v in A.fixed_env.split(",")); c = np.full(len(g), c0); dz = np.full(len(g), d0)
else:
    envs = {}
    for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
        envs.update(pickle.load(open(f, "rb"))["environments"])
    c = np.array([envs[int(i)]["c"] for i in g]); dz = np.array([envs[int(i)]["h0"] - envs[int(i)]["hr0"] for i in g])
h = np.linalg.norm(Y[:, :, None] - SP[:, None, :, :2], axis=-1); sl = (1500 / c)[:, None, None] * np.sqrt(h ** 2 + dz[:, None, None] ** 2)
SAVE = {}
for name, R, off in (("first", X[..., :S] * 1000, -6.6), ("peak", X[..., S:2 * S] * 1000, -0.2)):
    r = R - (sl + off); o = np.abs(r) > 20
    print(f"[{name}] TRAIN {len(g)} transits / {len(set(g.tolist()))} deployments: outliers |r| > 20 m {o.mean():.3%} of records "
          f"(> 10 m {(np.abs(r) > 10).mean():.3%}, > 50 m {(np.abs(r) > 50).mean():.3%}, > 100 m {(np.abs(r) > 100).mean():.3%})")
    if not o.any():
        continue
    v = r[o]
    print(f"  signed size: early (r < 0) {np.mean(v < 0):.0%}; quantiles 5/25/50/75/95 {np.percentile(v, [5, 25, 50, 75, 95]).round(1)}; "
          f"|r| quantiles 50/90/99 {np.percentile(np.abs(v), [50, 90, 99]).round(1)} m")
    bins = [0, 200, 400, 600, 800, 1000, 1500, 3000]
    print("  rate by horizontal range: " + " ".join(f"[{a},{b}) {o[(h >= a) & (h < b)].mean():.3%}" for a, b in zip(bins[:-1], bins[1:])
                                                    if ((h >= a) & (h < b)).sum() > 1000))
    nxt = o[:, 1:] & o[:, :-1]
    print(f"  clustering: P(outlier at the next point, same sensor | outlier) {nxt.sum() / o[:, :-1].sum():.1%} (base {o.mean():.3%}); "
          f"P(another sensor at the same point | outlier) {((o.sum(2) - 1).clip(0) * o.any(2)).sum() / o.sum() / (S - 1):.1%} per sensor; "
          f"outliers per (transit, sensor) with any: mean {o.sum(1)[o.any(1)].mean():.2f}, (transit, sensor) pairs with any {o.any(1).mean():.2%}")
    print(f"  measured range of the outlier records, quantiles 5/50/95: {np.percentile(R[o], [5, 50, 95]).round(1)} m; "
          f"model range there: {np.percentile((sl + off)[o], [5, 50, 95]).round(1)} m")
    SAVE[f"{name}_resid"] = v.astype(np.float32)
    SAVE[f"{name}_value"] = R[o].astype(np.float32)          # measured range: < 0 = missing-detection code
    u = np.unique(np.round(R[o][R[o] < 0], 1), return_counts=True)
    print(f"  negative (missing-detection) records: {np.mean(R[o] < 0):.1%} of the outliers, {np.mean(R < 0):.3%} of all records; "
          f"values (m, count): {list(zip(u[0][np.argsort(-u[1])][:4].tolist(), np.sort(u[1])[::-1][:4].tolist()))}")
    SAVE[f"{name}_rate_by_bin"] = np.array([o[(h >= a) & (h < b)].mean() if ((h >= a) & (h < b)).any() else 0.0
                                            for a, b in zip(bins[:-1], bins[1:])])
    SAVE["bins"] = np.array(bins, dtype=np.float64)
if A.save:
    np.savez(A.save, **SAVE)
    print(f"saved " + ", ".join(f"{k} {len(v)}" for k, v in SAVE.items()) + f" -> {A.save}")
