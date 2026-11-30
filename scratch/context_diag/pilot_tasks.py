"""Synthetic calibration pilot (19 November 2026, notes 13.19): fixed TEST tasks and their least-squares
solution, so the learned estimators (pilot_geom.py) and least squares are scored on identical tasks.

Task = one real held-out geometry (layout + transit, VALIDATION split of B3 or B3-env, from
pilot_geom_pool.py), its first n points as calibration points, an environment and range noise:
  peak  = s * sqrt(h^2 + dz^2) + N(0, 1.85 m)          (s = 1500 / c, dz = depth - receiver height)
  first = s * sqrt(h^2 + dz^2) - 6.6 m + N(0, 3.5 m)
  outliers: 0.02% of peak ranges get U(-60, 60) m extra
(the model found on training data alone, physics_check_train.py). Environments: b3env set from the
B2 prior (c 1470-1540 m/s, depth 30-120 m, receiver 1-5 m above the bottom); b3 set fixed at
c 1500, dz 49 (B3's environment).
--label-noise sd (20 Nov 2026, opt-in): GPS-like noise N(0, sd) per axis on the calibration positions
given to the estimators (ranges stay those of the true positions); saved as P_obs, least squares uses
P_obs; the geometries, environments and range noise are those of the noise-free set (separate rng).
Usage: pilot_tasks.py --set b3env|b3 [--n-tasks 2000] [--label-noise 2]
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classical_lm import calibrate  # noqa: E402

OUT = "output/eval_paper/context_diag/pilot"
NS = (20, 30, 40)


def ranges(P, G, s, dz, rng):
    h = np.linalg.norm(P[:, :, None] - G[:, None], axis=-1)                    # (M, 50, S)
    sl = s[:, None, None] * np.sqrt(h ** 2 + dz[:, None, None] ** 2)
    peak = sl + rng.normal(0, 1.85, sl.shape)
    out = rng.random(sl.shape) < 2e-4
    peak = peak + out * rng.uniform(-60, 60, sl.shape)
    first = sl - 6.6 + rng.normal(0, 3.5, sl.shape)
    return peak, first


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True, choices=("b3env", "b3"))
    ap.add_argument("--n-tasks", type=int, default=2000)
    ap.add_argument("--label-noise", type=float, default=0.0)
    A = ap.parse_args(); t0 = time.time()
    Z = np.load(os.path.join(OUT, "geom_pool.npz"))
    src = 1 if A.set == "b3env" else 0
    rng = np.random.default_rng([2026, 11, 19, src])
    idx = np.sort(rng.choice(np.flatnonzero(Z["val_src"] == src), A.n_tasks, replace=False))
    P = Z["val_P"][idx].astype(np.float64); G = Z["val_G"][idx].astype(np.float64); M = len(idx)
    if A.set == "b3env":
        c = rng.uniform(1470, 1540, M); dz = rng.uniform(30, 120, M) - rng.uniform(1, 5, M)
    else:
        c = np.full(M, 1500.0); dz = np.full(M, 49.0)
    s = 1500.0 / c
    peak, first = ranges(P, G, s, dz, rng)
    save = dict(P=P, G=G, peak=peak, first=first, s=s, dz=dz, idx=idx, gid=Z["val_gid"][idx])
    Pin = P
    if A.label_noise > 0:
        Pin = P + np.random.default_rng([2026, 11, 20, src, int(round(A.label_noise * 10))]).normal(0, A.label_noise, P.shape)
        save["P_obs"] = Pin; save["label_noise"] = A.label_noise
    print(f"[pilot_tasks] {A.set}, label noise {A.label_noise:g} m: {M} test tasks from {len(set(save['gid'].tolist()))} validation deployments", flush=True)
    for n in NS:
        t1 = time.time()
        s_ls, dz_ls, G_ls = calibrate(Pin[:, :n], peak[:, :n])
        e = np.linalg.norm(G_ls - G, axis=-1)
        save[f"ls_G_n{n}"] = G_ls; save[f"ls_s_n{n}"] = s_ls; save[f"ls_dz_n{n}"] = dz_ls
        print(f"  least squares, n = {n}: sensor error median {np.median(e):6.2f} mean {e.mean():7.2f} p90 {np.percentile(e, 90):7.2f} m | "
              f"c error median {np.median(np.abs(1500 / s_ls - c)):5.1f} m/s, dz error median {np.median(np.abs(dz_ls - dz)):5.1f} m "
              f"({time.time() - t1:.0f} s)", flush=True)
    np.savez_compressed(os.path.join(OUT, f"test_tasks_{A.set}" + (f"_ln{A.label_noise:g}" if A.label_noise > 0 else "") + ".npz"), **save)
    print(f"  saved ({time.time() - t0:.0f} s)", flush=True)
