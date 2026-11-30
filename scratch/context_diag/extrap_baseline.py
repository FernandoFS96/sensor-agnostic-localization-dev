"""Path-extrapolation baselines for the same-transit fallback protocol (20 November 2026, notes 13.21).

The source knows its own first n positions (GPS before it is lost) and must be localized at the points
after them. A tracker with no acoustics extrapolates its path from those fixes. Same transits as
eval_calibration.py --self-donor (load_pool / pairs with the same eval seeds and cap), points are one
time step apart:
  hold   the last fix
  cv5    constant velocity from a least-squares line through the last min(5, n) fixes
  quad   a least-squares quadratic in time through all n fixes (n >= 3)
MAE over the points after the context, averaged per eval seed, then over eval seeds.
Usage: extrap_baseline.py --data-dir <geometry_split> --n-ctx 1 10 20 30 [--eval-seeds 0,1,2]
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "eval"))
from eval_calibration import load_pool, pairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True); ap.add_argument("--n-ctx", type=int, nargs="+", default=[10])
ap.add_argument("--eval-seeds", default="0,1,2"); ap.add_argument("--cap-traj", type=int, default=6)
A = ap.parse_args()
by_gid = load_pool(A.data_dir, max(15, A.cap_traj * 3))


def fit_predict(t_fit, Y_fit, t_out, deg):
    """Per-transit polynomial in time: Y_fit (M, k, 2) at t_fit (k,) -> (M, len(t_out), 2)."""
    V = np.vander(t_fit, deg + 1); Vo = np.vander(t_out, deg + 1)
    coef = np.linalg.lstsq(V, Y_fit.transpose(1, 0, 2).reshape(len(t_fit), -1), rcond=None)[0]
    return (Vo @ coef).reshape(len(t_out), Y_fit.shape[0], 2).transpose(1, 0, 2)


print(f"[extrap_baseline] {A.data_dir}: {len(by_gid)} deployments", flush=True)
for n in A.n_ctx:
    res = {"hold": [], "cv5": [], "quad": []}
    for es in (int(z) for z in A.eval_seeds.split(",")):
        pr = pairs(by_gid, A.cap_traj, es, self_donor=True)
        Y = np.stack([c[1]["y"][:, :2] for c in pr]).astype(np.float64)       # (M, P, 2)
        P = Y.shape[1]; t_out = np.arange(n, P, dtype=np.float64); tgt = Y[:, n:]
        pred = {"hold": np.repeat(Y[:, n - 1:n], P - n, 1)}
        if n >= 2:
            k = min(5, n); pred["cv5"] = fit_predict(np.arange(n - k, n, dtype=np.float64), Y[:, n - k:n], t_out, 1)
        if n >= 3:
            pred["quad"] = fit_predict(np.arange(n, dtype=np.float64), Y[:, :n], t_out, 2)
        for m, pp in pred.items():
            res[m].append(np.linalg.norm(pp - tgt, axis=-1).mean())
    print(f"  n = {n}: points {n + 1}-{P} scored, {len(pr)} transits per eval seed | "
          + " | ".join(f"{m} MAE {np.mean(v):8.2f}" for m, v in res.items() if v), flush=True)
