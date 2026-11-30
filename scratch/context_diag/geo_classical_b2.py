"""Classical sensor calibration under VARYING environments (chirp B2 data, positions hidden).

Chirp B2 has one array layout and 3200 environments; the classical method is not told
the layout. Sensors are fitted from the first n points of another transit (robust
Huber fit of geo_classical_robust.py on bias-corrected peak ranges, training curve),
optionally alternating with a per-deployment range bias (pooled over sensors, or per
sensor) re-estimated from the calibration residuals. Then the targets are
trilaterated (robust) with the estimated sensors and the same bias treatment.
Usage: geo_classical_b2.py --data-dir <chirp B2 split> [--n 40]
"""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402
from b3_classical import est_sensors, trilaterate  # noqa: E402
from geo_classical_robust import range_curves, correct, irls, fit  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--n", type=int, default=40)
ap.add_argument("--max-gids", type=int, default=200)
A = ap.parse_args(); t0 = time.time()
curves = range_curves(A.data_dir)
D = C.load(A.data_dir, ["val", "test"], A.max_gids); own, _ = C.donors(D)
N, P, S = D["X"].shape[0], D["X"].shape[1], D["SP"].shape[1]; n = A.n
X = D["X"].double().numpy(); Y = D["Y"][..., :2].double().numpy(); SPt = D["SP"][..., :2].double().numpy()
Rc, sc = correct(X[..., S:2 * S] * 1000, curves["peak"])                        # (N, P, S) peak ranges
Pc = Y[own, :n]; Rcal, scal = Rc[own, :n], sc[own, :n]                          # calibration
print(f"[geo_classical_b2] {N} transits, {len(set(D['gid']))} deployments, {n} calibration points; positions hidden", flush=True)


def sensors(Rcal):
    Pm = np.repeat(Pc[:, None], S, 1).reshape(N * S, n, 2)
    lin = np.stack([est_sensors(Pc[i], Rcal[i]) for i in range(N)]).reshape(N * S, 2)
    r = Rcal.transpose(0, 2, 1).reshape(N * S, n); w = scal.transpose(0, 2, 1).reshape(N * S, n)
    return fit(Pm, r, 1 / w ** 2, lin, 1.5 * w).reshape(N, S, 2)


def targets(G, R):
    err = np.empty((N, P))
    for a in range(0, N, 500):
        sl = slice(a, min(a + 500, N)); nb = sl.stop - sl.start
        Pm = np.repeat(G[sl][:, None], P, 1).reshape(nb * P, S, 2)
        Rm = R[sl].reshape(nb * P, S); Wm = (1 / sc[sl] ** 2).reshape(nb * P, S); Hm = (1.5 * sc[sl]).reshape(nb * P, S)
        lin = np.concatenate([trilaterate(G[sl][i], R[sl][i]) for i in range(nb)])
        best, bf = None, None
        for s0 in (lin, np.repeat(G[sl].mean(1), P, 0)):
            s, f = irls(Pm, Rm, Wm, s0, Hm)
            if best is None: best, bf = s, f
            else:
                m = f < bf; best = np.where(m[:, None], s, best); bf = np.where(m, f, bf)
        err[sl] = np.linalg.norm(best.reshape(nb, P, 2) - Y[sl], axis=-1)
    return err.mean(1)


for mode in ("training curve only", "+ deployment bias (pooled)", "+ deployment bias per sensor"):
    b = np.zeros((N, 1, S))
    for it in range(1 if mode == "training curve only" else 4):              # alternate sensors and bias
        G = sensors(Rcal - b)
        res = Rcal - np.linalg.norm(Pc[:, :, None] - G[:, None], axis=-1)    # (N, n, S)
        if mode == "+ deployment bias (pooled)":
            b = np.repeat(np.median(res.reshape(N, -1), 1)[:, None, None], S, 2)
        elif mode == "+ deployment bias per sensor":
            b = np.median(res, 1)[:, None, :]
    e = np.linalg.norm(G - SPt, axis=-1)
    loc = targets(G, Rc - b)
    print(f"  {mode:30s} sensor error median {np.median(e):6.2f} mean {e.mean():7.2f} p90 {np.percentile(e, 90):7.2f} | "
          f"full classical localization MAE {loc.mean():6.2f} median transit {np.median(loc):5.2f}  ({time.time() - t0:.0f} s)", flush=True)
loc = targets(SPt, Rc - np.median((Rcal - np.linalg.norm(Pc[:, :, None] - SPt[:, None], axis=-1)).reshape(N, -1), 1)[:, None, None])
print(f"  reference: true positions + pooled deployment bias      localization MAE {loc.mean():6.2f}")
