"""Checks on the B3-env dataset (scratch/gen_calib_env.sh), against B3.

1. environments: one per deployment, ranges of each parameter;
2. layouts and transits: distinct across deployments; array span and transit-to-array
   distance at points 0/10/20/30/40/49 compared with B3 (same recipe, so they should match);
3. processed split: sizes, feature shape, finite values;
4. ranging quality on held-out deployments: per-deployment peak-range bias against the
   true slant range (spread across deployments is what the environment adds), scatter
   and outliers, with B3 for reference.
Usage: check_calib_env.py --raw <hermite_distinct> --proc <geometry_split> --b3-raw <B3 hermite_distinct>
"""
import argparse, glob, os, pickle
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True); ap.add_argument("--proc", required=True); ap.add_argument("--b3-raw", required=True)
ap.add_argument("--n-sets", type=int, default=300)
A = ap.parse_args()

envs, pos = {}, {}
for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
    m = pickle.load(open(f, "rb"))
    envs.update(m["environments"]); pos.update({k[0]: v for k, v in m["positions"].items()})
print(f"1. environments drawn: {len(envs)}, layouts recorded: {len(pos)}")
for k in ("h0", "hr0", "c", "c2", "k"):
    v = np.array([e[k] for e in envs.values()])
    print(f"   {k:4s} {v.min():8.2f} .. {v.max():8.2f}  (mean {v.mean():.2f})")
r = np.array([envs[p]["c2"] / envs[p]["c"] for p in envs]); print(f"   c2/c {r.min():.3f} .. {r.max():.3f}")
ht = np.array([envs[p]["ht0"] - envs[p]["h0"] for p in envs]); print(f"   source at the surface: {np.allclose(ht, 0)}")


def geo_stats(raw, ids):
    span, dist = [], []
    for p in ids:
        d = os.path.join(raw, f"position_set_{p:02d}", "channel_option_0.1", "random")
        sp = np.load(os.path.join(d, "channel_info", "sensor_positions_0.1.npy"))
        tr = np.load(os.path.join(d, "trajectory", "trajectories.npy"))        # (3, ntr, ppt)
        span.append(np.ptp(sp[:2], axis=1).mean())
        c = sp[:2].mean(1)
        dist.append(np.linalg.norm(tr[:2, :, [0, 10, 20, 30, 40, 49]].transpose(1, 2, 0) - c, axis=-1))
    return np.array(span), np.concatenate(dist)


ids = sorted(pos)
rng = np.random.default_rng(0)
pick = sorted(rng.choice(ids, size=min(A.n_sets, len(ids)), replace=False).tolist())
xy = np.stack([pos[p][:2].ravel() for p in ids])
print(f"2. distinct layouts: {len(np.unique(xy.round(6), axis=0))} / {len(ids)}")
t0 = [np.load(os.path.join(A.raw, f"position_set_{p:02d}", "channel_option_0.1", "random", "trajectory",
                           "trajectories.npy"))[:, 0, :3].ravel() for p in pick[:100]]
print(f"   distinct first transits (100 sampled deployments): {len(np.unique(np.stack(t0).round(6), axis=0))} / 100")
b3_ids = sorted(rng.choice(10000, size=A.n_sets, replace=False).tolist())
for name, (sp, ds) in {"B3-env": geo_stats(A.raw, pick), "B3": geo_stats(A.b3_raw, b3_ids)}.items():
    print(f"   {name:7s} array span mean {sp.mean():6.0f} m | transit-array distance median at points 0/10/20/30/40/49: "
          f"{np.median(ds, 0).round(0).astype(int).tolist()} m")

print("3. processed split")
meta = pickle.load(open(os.path.join(A.proc, "metadata.pkl"), "rb"))
print(f"   features {meta.get('features')} {meta.get('feature_names')} tau {meta.get('tau')} n_sensors {meta.get('n_sensors')}")
for pool in ("val", "test"):
    S = pickle.load(open(os.path.join(A.proc, f"{pool}_data.pkl"), "rb"))
    X = np.stack([s["X"] for s in S[:2000]])
    print(f"   {pool}: {len(S):,} transits, {len({int(s['geometry_id']) for s in S})} deployments, "
          f"X {X.shape[1:]}, finite {np.isfinite(X).all()}")
print(f"   train: {len(meta['train_geometry_ids']):,} transits, {len(set(meta['train_geometry_ids']))} deployments")


def ranging(S, env_of, n_dep=200):
    keep = sorted({int(s["geometry_id"]) for s in S})[:n_dep]; keep_s = set(keep)
    by = {}
    for s in S:
        g = int(s["geometry_id"])
        if g in keep_s:
            by.setdefault(g, []).append(s)
    bias, scat, outl = [], [], []
    for g in keep:
        ss = by[g]; sp = ss[0]["sensor_pos"]; ns = sp.shape[0]
        y = np.stack([s["y"] for s in ss]); X = np.stack([s["X"] for s in ss])
        hr = np.linalg.norm(y[..., None, :2] - sp[None, None, :, :2], axis=-1)
        dz = env_of(g)
        e = X[..., ns:2 * ns] * 1000 - np.sqrt(hr ** 2 + dz ** 2)
        b = np.median(e); bias.append(b)
        scat.append(1.4826 * np.median(np.abs(e - b))); outl.append(np.mean(np.abs(e - b) > 20))
    return np.array(bias), np.array(scat), np.array(outl)


print("4. peak-range error against the true slant range, per held-out deployment (200 deployments)")
S = pickle.load(open(os.path.join(A.proc, "val_data.pkl"), "rb"))
b, s, o = ranging(S, lambda g: envs[g]["h0"] - envs[g]["hr0"])
print(f"   B3-env: bias across deployments p5/p50/p95 {np.percentile(b, [5, 50, 95]).round(1).tolist()} m | "
      f"scatter median {np.median(s):.1f} m | outliers >20 m {o.mean():.1%}")
B3 = os.path.join(os.path.dirname(A.b3_raw.rstrip('/')), "hermite_distinct", "processed_delay", "geometry_split", "val_data.pkl")
if os.path.exists(B3):
    S = pickle.load(open(B3, "rb"))
    b, s, o = ranging(S, lambda g: 49.0)
    print(f"   B3    : bias across deployments p5/p50/p95 {np.percentile(b, [5, 50, 95]).round(1).tolist()} m | "
          f"scatter median {np.median(s):.1f} m | outliers >20 m {o.mean():.1%}")
