"""Classical SOURCE localization on B3 with the robust ranging of geo_classical_robust.py (CPU).

Every target point is fitted from its ten bias-corrected ranges (peak, or both ranges)
by Huber Gauss-Newton, started from linear trilateration and from the array centroid,
given (a) the true sensor positions, (b) the robust classical calibration from the
first n points of another transit (saved by geo_classical_robust.py).
Usage: src_classical_robust.py --data-dir <B3 split> --train-cell <cell> [--n 40]
"""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402
from b3_classical import trilaterate  # noqa: E402
from geo_classical_robust import range_curves, correct, irls  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--train-cell", required=True)
ap.add_argument("--n", type=int, default=40); ap.add_argument("--max-gids", type=int, default=200)
ap.add_argument("--saved", default=os.path.join(REPO, "output/eval_paper/context_diag/b3_classical_robust.npz"))
A = ap.parse_args(); t0 = time.time()
curves = range_curves(A.train_cell)
D = C.load(A.data_dir, ["val", "test"], A.max_gids)
N, P, S = D["X"].shape[0], D["X"].shape[1], D["SP"].shape[1]
X = D["X"].double().numpy(); Y = D["Y"][..., :2].double().numpy()
first = X[..., :S] * 1000; peak = X[..., S:2 * S] * 1000                          # (N, P, S)
fc, fs = correct(first, curves["first"]); pc, ps = correct(peak, curves["peak"])
sv = np.load(A.saved)
st = sv["straightness"]; strt = st <= np.quantile(st, 0.1)
geoms = {"true positions": D["SP"][..., :2].double().numpy(),
         "robust calibration (peak)": sv["robust, peak, corrected"],
         "linear calibration (first)": sv["linear LS, first arrival"]}
print(f"[src_classical_robust] {N} transits x {P} points, sensor geometries: {list(geoms)}", flush=True)
for gname, G in geoms.items():
    for rname, (R, W, H) in {"peak": (pc, 1 / ps ** 2, 1.5 * ps),
                             "both": (np.concatenate([fc, pc], -1), np.concatenate([1 / fs ** 2, 1 / ps ** 2], -1),
                                      np.concatenate([1.5 * fs, 1.5 * ps], -1))}.items():
        err = np.empty((N, P))
        for a in range(0, N, 1000):
            sl = slice(a, min(a + 1000, N)); nb = sl.stop - sl.start
            Gs = G[sl]; Gk = np.concatenate([Gs, Gs], 1) if rname == "both" else Gs        # (nb, k, 2)
            Pm = np.repeat(Gk[:, None], P, 1).reshape(nb * P, -1, 2)
            Rm, Wm, Hm = (z[sl].reshape(nb * P, -1) for z in (R, W, H))
            lin = np.concatenate([trilaterate(Gs[i], pc[sl][i]) for i in range(nb)])        # linear start, peak ranges
            best, bf = None, None
            for s0 in (lin, np.repeat(Gs.mean(1), P, 0)):
                s, f = irls(Pm, Rm, Wm, s0, Hm)
                if best is None: best, bf = s, f
                else:
                    m = f < bf; best = np.where(m[:, None], s, best); bf = np.where(m, f, bf)
            err[sl] = np.linalg.norm(best.reshape(nb, P, 2) - Y[sl], axis=-1)
        loc = err.mean(1)
        print(f"  sensors: {gname:28s} ranges: {rname:4s} -> localization MAE {loc.mean():7.2f}  median transit {np.median(loc):5.2f}  "
              f"median point {np.median(err):5.2f}  p90 point {np.percentile(err, 90):6.2f} | straightest-calibration 10% {loc[strt].mean():6.2f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
