"""Classical source localization on chirp B2 (known sensor positions), robust ranging (CPU).

Ranges bias-corrected with a curve from training layouts (as geo_classical_robust.py),
optionally re-centred per deployment with the calibration points (first n points of
another transit, donors as ctx_controls.py): the median residual of each sensor (or
of all sensors pooled) at the calibration points is subtracted (the classical use of
the context). Huber Gauss-Newton per target point from linear trilateration and the
array centroid.
Usage: src_classical_b2.py --data-dir <chirp B2 split> [--n 10]
"""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402
from b3_classical import trilaterate  # noqa: E402
from geo_classical_robust import range_curves, correct, irls  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--n", type=int, default=10)
ap.add_argument("--max-gids", type=int, default=200)
A = ap.parse_args(); t0 = time.time()
curves = range_curves(A.data_dir)
D = C.load(A.data_dir, ["val", "test"], A.max_gids); own, _ = C.donors(D)
N, P, S = D["X"].shape[0], D["X"].shape[1], D["SP"].shape[1]
X = D["X"].double().numpy(); Y = D["Y"][..., :2].double().numpy(); SP = D["SP"][..., :2].double().numpy()
d = np.linalg.norm(Y[:, :, None] - SP[:, None], axis=-1)                         # true ranges (N, P, S)
print(f"[src_classical_b2] {N} transits, {len(set(D['gid']))} deployments, {A.n} calibration points", flush=True)
for rname, j in (("first", 0), ("peak", 1)):
    R0 = X[..., j * S:(j + 1) * S] * 1000
    Rc, sc = correct(R0, curves[rname])
    res_cal = Rc[own, :A.n] - d[own, :A.n]                                        # (N, n, S) calibration residuals
    variants = {"training curve only": Rc,
                "+ deployment bias (pooled)": Rc - np.median(res_cal.reshape(N, -1), 1)[:, None, None],
                "+ deployment bias per sensor": Rc - np.median(res_cal, 1)[:, None, :]}
    for vname, R in variants.items():
        err = np.empty((N, P))
        for a in range(0, N, 500):
            sl = slice(a, min(a + 500, N)); nb = sl.stop - sl.start
            Gs = SP[sl]; Pm = np.repeat(Gs[:, None], P, 1).reshape(nb * P, S, 2)
            Rm = R[sl].reshape(nb * P, S); Wm = (1 / sc[sl] ** 2).reshape(nb * P, S); Hm = (1.5 * sc[sl]).reshape(nb * P, S)
            lin = np.concatenate([trilaterate(Gs[i], R[sl][i]) for i in range(nb)])
            best, bf = None, None
            for s0 in (lin, np.repeat(Gs.mean(1), P, 0)):
                s, f = irls(Pm, Rm, Wm, s0, Hm)
                if best is None: best, bf = s, f
                else:
                    m = f < bf; best = np.where(m[:, None], s, best); bf = np.where(m, f, bf)
            err[sl] = np.linalg.norm(best.reshape(nb, P, 2) - Y[sl], axis=-1)
        loc = err.mean(1)
        print(f"  {rname:5s} ranges, {vname:30s} localization MAE {loc.mean():7.2f}  median transit {np.median(loc):5.2f}  "
              f"median point {np.median(err):5.2f}  p90 point {np.percentile(err, 90):6.2f}  ({time.time() - t0:.0f} s)", flush=True)
