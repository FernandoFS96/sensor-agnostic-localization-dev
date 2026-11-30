"""Checks on the tone dataset with unseen layouts and environments (scratch/gen_tone_env.sh), against B1.
1. environments per deployment and their ranges; 2. layouts and transits distinct; array span and
transit-to-array distance at points 0/10/20/30/40/49 against B1 (same layout recipe); 3. processed
split sizes, feature shape (B1/B2: (50, 2010)), finite values; 4. disk per deployment.
Usage: check_tone_env.py --raw <hermite_distinct> --proc <geometry_split> --b1-raw <B1 hermite_distinct>
"""
import argparse, glob, os, pickle, subprocess
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--proc", required=True)
ap.add_argument("--b1-raw", required=True); ap.add_argument("--n-sets", type=int, default=300)
A = ap.parse_args()
envs, pos = {}, {}
for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
    m = pickle.load(open(f, "rb")); envs.update(m["environments"]); pos.update({k[0]: v for k, v in m["positions"].items()})
print(f"1. environments drawn: {len(envs)}, layouts recorded: {len(pos)}")
for k in ("h0", "hr0", "c", "c2", "k"):
    v = np.array([e[k] for e in envs.values()]); print(f"   {k:4s} {v.min():8.2f} .. {v.max():8.2f}  (mean {v.mean():.2f})")
print(f"   source at the surface: {np.allclose([e['ht0'] - e['h0'] for e in envs.values()], 0)}")


def geo(raw, ids):
    span, dist = [], []
    for p in ids:
        d = os.path.join(raw, f"position_set_{p:02d}", "channel_option_0.1", "random")
        sp = np.load(os.path.join(d, "channel_info", "sensor_positions_0.1.npy")); tr = np.load(os.path.join(d, "trajectory", "trajectories.npy"))
        span.append(np.ptp(sp[:2], axis=1).mean()); c = sp[:2].mean(1)
        dist.append(np.linalg.norm(tr[:2, :, [0, 10, 20, 30, 40, 49]].transpose(1, 2, 0) - c, axis=-1))
    return np.array(span), np.concatenate(dist)


ids = sorted(pos); rng = np.random.default_rng(0)
pick = sorted(rng.choice(ids, size=min(A.n_sets, len(ids)), replace=False).tolist())
xy = np.stack([pos[p][:2].ravel() for p in ids])
print(f"2. distinct layouts: {len(np.unique(xy.round(6), axis=0))} / {len(ids)}")
b1_ids = sorted(rng.choice(10000, size=A.n_sets, replace=False).tolist())
for name, (sp, ds) in {"new": geo(A.raw, pick), "B1": geo(A.b1_raw, b1_ids)}.items():
    print(f"   {name:4s} array span mean {sp.mean():6.0f} m (p10/p90 {np.percentile(sp, 10):.0f}/{np.percentile(sp, 90):.0f}) | "
          f"transit-array distance median at points 0/10/20/30/40/49: {np.median(ds, 0).round(0).astype(int).tolist()} m")
print("3. processed split")
for pool in ("train", "val", "test"):
    f = os.path.join(A.proc, f"{pool}_data.pkl")
    if not os.path.exists(f):
        print(f"   {pool}: missing"); continue
    S = pickle.load(open(f, "rb")); X = np.stack([s["X"] for s in S[:500]])
    print(f"   {pool}: {len(S):,} transits, {len({int(s['geometry_id']) for s in S})} deployments, X {X.shape[1:]} {X.dtype}, finite {np.isfinite(X).all()}")
du = subprocess.run(["du", "-sk", A.raw], capture_output=True, text=True).stdout.split()[0]
print(f"4. raw {int(du) / 1024:.0f} MB for {len(ids)} deployments = {int(du) / 1024 / max(len(ids), 1):.1f} MB each")
