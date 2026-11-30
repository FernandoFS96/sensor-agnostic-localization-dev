"""Chirp B2 floor with the right noise model (24 Nov 2026, notes 13.30, open issue 5).

The chirp range features are matched-filter tap indices: every peak and first-arrival range lies exactly on a
4.99 m grid (1500 / (601 taps x 0.5 Hz); no sub-sample interpolation in data/process_data.py), so the peak-range
error is close to uniform over one cell (residual sd 1.45 m = 5 / sqrt(12), excess kurtosis -0.95), with no
correlation between the two ranges, across sensors or along a transit. Least squares assumes Gaussian errors and
is far from optimal for bounded ones. Here, with the TRUE sensor positions and environment as in the floor:
  ls          robust least squares on the peak ranges (the earlier floor, floor_check_b2c.py "peak")
  box_mean    posterior mean of the source position under a soft box likelihood per sensor,
              prod_s sigmoid((h + slack - |R_s - s x slant_s(x)|) / tau), h = half a cell, on a 0.2 m grid of
              +-W m around the least-squares estimate (uniform prior there)
  box_center  the grid point of highest box likelihood (ties: the one nearest the box mean)
Same transits as eval_calibration.py (eval seed 0, cap_traj 6); a subset of --max-transits for the grid.
Evaluation only, CPU. Usage: floor_check_uniform.py [--max-transits 800] [--slack 0.3] [--tau 0.3]
"""
import argparse, glob, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "eval"))
from eval_calibration import load_pool, pairs  # noqa: E402
from b3_classical import trilaterate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data/pathD_chirp/hermite_distinct/processed_delay/geometry_split")
ap.add_argument("--raw", default="data/pathD_chirp/hermite_distinct")
ap.add_argument("--max-transits", type=int, default=800); ap.add_argument("--eval-seed", type=int, default=0)
ap.add_argument("--cap-traj", type=int, default=6); ap.add_argument("--window", type=float, default=8.0)
ap.add_argument("--res", type=float, default=0.2); ap.add_argument("--slack", type=float, default=0.3)
ap.add_argument("--tau", type=float, default=0.3); ap.add_argument("--cell", type=float, default=1500.0 / (601 * 0.5))
ap.add_argument("--learned", default="output/eval_paper/context_diag/fin_b2c_n10/per_transit.npz")
A = ap.parse_args(); t0 = time.time()
envs = {}
for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
    envs.update(pickle.load(open(f, "rb"))["environments"])
by_gid = load_pool(A.data_dir, max(15, A.cap_traj * 3))
pr = pairs(by_gid, A.cap_traj, A.eval_seed)
rng = np.random.default_rng(0); sel = np.sort(rng.choice(len(pr), min(A.max_transits, len(pr)), replace=False))
pr = [pr[i] for i in sel]
X = np.stack([tg["X"] for _, tg, _ in pr]).astype(np.float64); Y = np.stack([tg["y"][:, :2] for _, tg, _ in pr]).astype(np.float64)
G = np.stack([tg["sp"][:, :2] for _, tg, _ in pr]).astype(np.float64)
GID = np.array([g for g, _, _ in pr]); TRJ = np.array([tg["traj"] for _, tg, _ in pr])
N, P, S = X.shape[0], X.shape[1], G.shape[1]
s_all = np.array([1500.0 / envs[int(g)]["c"] for g in GID]); dz_all = np.array([envs[int(g)]["h0"] - envs[int(g)]["hr0"] for g in GID])
H = A.cell / 2
print(f"[floor_check_uniform] {N} transits ({len(set(GID.tolist()))} deployments), cell {A.cell:.4f} m, half-cell {H:.3f} m, "
      f"slack {A.slack} m, tau {A.tau} m, grid +-{A.window} m at {A.res} m", flush=True)


def ls_localize(Gt, s, dz, Rm, iters=40, d=3.0):
    """Robust LS (Huber 3 m) of the points of one transit: Rm (P, S) peak ranges."""
    hr = np.sqrt(np.maximum((Rm / s) ** 2 - dz ** 2, 1.0)); x = trilaterate(Gt, hr); lam = np.full(len(x), 1e-2)
    def cost(x):
        df = x[:, None] - Gt[None]; Dd = np.sqrt((df ** 2).sum(-1) + dz ** 2) + 1e-9; e = s * Dd - Rm
        a = np.abs(e); return np.where(a <= d, 0.5 * e ** 2, d * (a - 0.5 * d)).sum(1), df, Dd, e
    f, df, Dd, e = cost(x)
    for _ in range(iters):
        J = s * df / Dd[..., None]; w = np.minimum(1.0, d / np.maximum(np.abs(e), 1e-9))
        Hh = np.einsum("pk,pki,pkj->pij", w, J, J); g = np.einsum("pk,pki,pk->pi", w, J, e)
        Hh = Hh + lam[:, None, None] * (np.trace(Hh, axis1=1, axis2=2)[:, None, None] / 2 * np.eye(2) + 1e-6 * np.eye(2))
        xn = x - np.linalg.solve(Hh, g[..., None])[..., 0]; fn, dfn, Dn, en = cost(xn); b = fn < f
        x = np.where(b[:, None], xn, x); f = np.where(b, fn, f); df = np.where(b[:, None, None], dfn, df)
        Dd = np.where(b[:, None], Dn, Dd); e = np.where(b[:, None], en, e); lam = np.where(b, lam * 0.3, lam * 10).clip(1e-6, 1e6)
    return x


off = np.arange(-A.window, A.window + 1e-9, A.res); OX, OY = np.meshgrid(off, off, indexing="ij")
OFF = np.stack([OX.ravel(), OY.ravel()], -1)                                  # (K, 2)
err = {k: np.empty((N, P)) for k in ("ls", "box_mean", "box_center")}
for i in range(N):
    Rm = X[i][:, S:2 * S] * 1000; s, dz = s_all[i], dz_all[i]
    x0 = ls_localize(G[i], s, dz, Rm)
    C = x0[:, None, :] + OFF[None]                                             # (P, K, 2)
    pred = s * np.sqrt(((C[:, :, None, :] - G[i][None, None]) ** 2).sum(-1) + dz ** 2)   # (P, K, S)
    e = np.abs(pred - Rm[:, None, :])
    logl = -np.logaddexp(0.0, -(H + A.slack - e) / A.tau).sum(-1)              # log prod sigmoid, (P, K)
    w = np.exp(logl - logl.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    xm = (w[..., None] * C).sum(1)
    top = logl >= logl.max(1, keepdims=True) - 1e-6                            # ties of the maximum
    dist = np.where(top, ((C - xm[:, None]) ** 2).sum(-1), np.inf)
    xc = C[np.arange(P), dist.argmin(1)]
    for k, xh in (("ls", x0), ("box_mean", xm), ("box_center", xc)):
        err[k][i] = np.linalg.norm(xh - Y[i], axis=-1)
    if i % 200 == 0:
        print(f"  {i + 1}/{N} transits, {time.time() - t0:.0f} s", flush=True)
for k, e in err.items():
    print(f"  {k:10s} MAE {e.mean():5.3f} m (median point {np.median(e):5.3f})", flush=True)
if A.learned and os.path.exists(A.learned):
    Z = np.load(A.learned); key = {(int(g), int(tj)): i for i, (g, tj) in enumerate(zip(GID, TRJ))}
    for mlab in ("new", "new_ens"):
        k = (Z["model"] == mlab) & (Z["eval_seed"] == A.eval_seed)
        acc = {}
        for g, tj, v in zip(Z["gid"][k], Z["traj"][k], Z["mae"][k]):
            if (int(g), int(tj)) in key:
                acc.setdefault(key[(int(g), int(tj))], []).append(v)
        idx = np.array(sorted(acc)); lv = np.array([np.mean(acc[j]) for j in idx])
        print(f"  learned {mlab:8s} on the same {len(idx)} transits: MAE {lv.mean():5.3f} m | ls {err['ls'].mean(1)[idx].mean():5.3f}, "
              f"box mean {err['box_mean'].mean(1)[idx].mean():5.3f}, box center {err['box_center'].mean(1)[idx].mean():5.3f}", flush=True)
print(f"[floor_check_uniform] done in {time.time() - t0:.0f} s", flush=True)
