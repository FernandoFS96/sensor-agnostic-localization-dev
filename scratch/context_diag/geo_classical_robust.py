"""Stronger classical calibration on B3 (evaluation only, CPU).

Same transits and donors as geo_classical.py (first n points of another transit of
the same deployment). Each sensor's position is fitted to the calibration points'
known source positions and the measured ranges (2-D: sources at 0 m, sensors at
1 m depth). Variants, from the old baseline up:

  linear LS, first arrival      the old baseline (b3_classical.est_sensors)
  nonlinear LS, first arrival   Gauss-Newton on |p - s| = r, plain squares
  robust, first, corrected      ranges bias-corrected (calibration curve from the
                                training layouts), Huber loss
  robust, peak, corrected       same with the strongest-arrival range
  robust, both, corrected       both ranges, weighted by their scatter

Bias correction: median of (measured - true range) in 25 m bins of the measured
range, from the first 300 training layouts of the g8000_t10 cell, interpolated;
scatter (MAD) per bin gives the weights and the Huber scale. Nonlinear fits start
from the linear LS solution and from its mirror image across the calibration
points' principal axis (and the calibration centroid); the lowest robust cost wins.

Each variant's positions are passed to a localizer given positions (the step-1
model trained with position error), run on the CPU.

Usage: geo_classical_robust.py --data-dir <B3 split> --train-cell <cell dir> --ckpt <best.pt>
       [--n 40] [--threads 24]
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402
from b3_classical import est_sensors  # noqa: E402

BINS = np.arange(0.0, 3000.0 + 25.0, 25.0)


def range_curves(cell, n_layouts=300):
    """Bias and MAD of the first-arrival and peak ranges vs measured range, from training layouts."""
    S = pickle.load(open(os.path.join(cell, "train_data.pkl"), "rb"))
    keep = set(sorted({int(s["geometry_id"]) for s in S})[:n_layouts])
    meas = {"first": [], "peak": []}; true = []
    for s in S:
        if int(s["geometry_id"]) not in keep:
            continue
        X = np.asarray(s["X"], np.float64); y = np.asarray(s["y"], np.float64); sp = np.asarray(s["sensor_pos"], np.float64)
        ns = sp.shape[0]
        true.append(np.linalg.norm(y[:, None, :2] - sp[None, :, :2], axis=-1).ravel())
        meas["first"].append((X[:, :ns] * 1000).ravel()); meas["peak"].append((X[:, ns:2 * ns] * 1000).ravel())
    del S
    d = np.concatenate(true)
    out = {}
    for k in meas:
        r = np.concatenate(meas[k]); e = r - d
        c = 0.5 * (BINS[1:] + BINS[:-1]); med = np.full(len(c), np.nan); mad = np.full(len(c), np.nan)
        for i in range(len(c)):
            s = (r >= BINS[i]) & (r < BINS[i + 1])
            if s.sum() >= 200:
                med[i] = np.median(e[s]); mad[i] = 1.4826 * np.median(np.abs(e[s] - med[i]))
        ok = ~np.isnan(med)
        out[k] = (c[ok], med[ok], mad[ok])
        print(f"  [{k}] training layouts {len(keep)}: bias {np.interp([100, 300, 600, 1000, 1500], c[ok], med[ok]).round(1)} m "
              f"and scatter {np.interp([100, 300, 600, 1000, 1500], c[ok], mad[ok]).round(1)} m at 100/300/600/1000/1500 m", flush=True)
    return out


def correct(r, curve):
    c, med, mad = curve
    return r - np.interp(r, c, med), np.interp(r, c, mad)


def irls(P, R, W, s0, huber, iters=40):
    """Batched robust Gauss-Newton (Levenberg damping). P (M, k, 2) source positions,
    R (M, k) ranges, W (M, k) weights, s0 (M, 2) start, huber (M, k) scale or None.
    Returns s (M, 2) and the final robust cost (M,)."""
    s = s0.copy(); lam = np.full(len(s), 1e-2)

    def cost(s):
        d = np.linalg.norm(P - s[:, None], axis=-1) + 1e-9
        e = d - R
        if huber is None:
            rho = 0.5 * e ** 2
        else:
            a = np.abs(e); rho = np.where(a <= huber, 0.5 * e ** 2, huber * (a - 0.5 * huber))
        return (W * rho).sum(1), d, e

    f, d, e = cost(s)
    for _ in range(iters):
        J = (s[:, None] - P) / d[..., None]                                   # (M, k, 2) d e / d s
        w = W if huber is None else W * np.minimum(1.0, huber / np.maximum(np.abs(e), 1e-9))
        H = np.einsum("mk,mki,mkj->mij", w, J, J); g = np.einsum("mk,mki,mk->mi", w, J, e)
        H = H + lam[:, None, None] * (np.eye(2)[None] * (np.trace(H, axis1=1, axis2=2)[:, None, None] / 2 + 1e-6))
        step = -np.linalg.solve(H, g[..., None])[..., 0]
        sn = s + step
        fn, dn, en = cost(sn)
        better = fn < f
        s = np.where(better[:, None], sn, s); f = np.where(better, fn, f)
        d = np.where(better[:, None], dn, d); e = np.where(better[:, None], en, e)
        lam = np.where(better, lam * 0.3, lam * 10.0).clip(1e-6, 1e6)
    return s, f


def fit(P, ranges, weights, s_lin, huber):
    """Best of three starts (linear LS, its mirror across the principal axis, centroid)."""
    c = P.mean(1)
    _, _, Vh = np.linalg.svd(P - c[:, None], full_matrices=False)
    u = Vh[:, 0]
    r = s_lin - c
    mirror = c + 2 * (r * u).sum(-1, keepdims=True) * u - r
    best_s, best_f = None, None
    for s0 in (s_lin, mirror, c + 1e-3):
        s, f = irls(P, ranges, weights, s0, huber)
        if best_s is None:
            best_s, best_f = s, f
        else:
            m = f < best_f
            best_s = np.where(m[:, None], s, best_s); best_f = np.where(m, f, best_f)
    return best_s


@t.no_grad()
def localize(model, D, own, n, ym, ys, SP, batch=64):
    N = len(D["gid"]); loc = np.empty(N)
    for a in range(0, N, batch):
        idx = np.arange(a, min(a + batch, N)); o = own[idx]
        cx = D["X"][o, :n]; cy = (D["Y"][o, :n] - ym) / ys
        mean = model(cx, cy, D["X"][idx], None, sensor_pos=SP[idx])[0]
        loc[idx] = ((mean * ys + ym)[..., :2] - D["Y"][idx][..., :2]).norm(dim=-1).mean(1).numpy()
    return loc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--train-cell", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-gids", type=int, default=200)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(REPO, "output/eval_paper/context_diag/b3_classical_robust.npz"))
    A = ap.parse_args()
    t.set_num_threads(A.threads)
    t0 = time.time()
    curves = range_curves(A.train_cell)
    D = C.load(A.data_dir, ["val", "test"], A.max_gids)
    own, _ = C.donors(D)
    N, S = len(D["gid"]), D["SP"].shape[1]
    n = A.n
    P = D["Y"][own, :n, :2].double().numpy()                                  # (N, n, 2)
    Xd = D["X"][own, :n].double().numpy()
    first = Xd[..., :S] * 1000; peak = Xd[..., S:2 * S] * 1000                # (N, n, S)
    SPt = D["SP"][..., :2].double().numpy()
    st = np.array([(lambda sv: sv[1] / sv[0])(np.linalg.svd(p - p.mean(0), compute_uv=False)) for p in P])
    # per-sensor problems, flattened to M = N * S
    Pm = np.repeat(P[:, None], S, 1).reshape(N * S, n, 2)
    f_m = first.transpose(0, 2, 1).reshape(N * S, n); p_m = peak.transpose(0, 2, 1).reshape(N * S, n)
    s_lin = np.stack([est_sensors(P[i], first[i]) for i in range(N)]).reshape(N * S, 2)
    fc, fs = correct(f_m, curves["first"]); pc, ps = correct(p_m, curves["peak"])
    one = np.ones_like(f_m)
    variants = {"linear LS, first arrival": s_lin}
    variants["nonlinear LS, first arrival"] = fit(Pm, f_m, one, s_lin, None)
    variants["robust, first, corrected"] = fit(Pm, fc, 1 / fs ** 2, s_lin, 1.5 * fs)
    variants["robust, peak, corrected"] = fit(Pm, pc, 1 / ps ** 2, s_lin, 1.5 * ps)
    variants["robust, both, corrected"] = fit(np.concatenate([Pm, Pm], 1), np.concatenate([fc, pc], 1),
                                              np.concatenate([1 / fs ** 2, 1 / ps ** 2], 1), s_lin,
                                              np.concatenate([1.5 * fs, 1.5 * ps], 1))
    print(f"[geo_classical_robust] {N} transits, {len(set(D['gid']))} deployments, {n} calibration points; "
          f"fits done in {time.time() - t0:.0f} s", flush=True)
    b = C.E.load_model(A.ckpt, t.device("cpu"))
    model, ym, ys = b["model"], b["ym"], b["ys"]
    qs = np.quantile(st, [0, .1, 1])
    save = {"straightness": st}
    rows = []
    for k, s in variants.items():
        s = s.reshape(N, S, 2)
        e = np.linalg.norm(s - SPt, axis=-1)
        SP = D["SP"].clone(); SP[..., :2] = t.from_numpy(s).float()
        loc = localize(model, D, own, n, ym, ys, SP)
        save[k] = s; save[k + "__loc"] = loc
        strt = st <= qs[1]
        rows.append(f"  {k:30s} sensor error median {np.median(e):6.2f} mean {e.mean():7.2f} p90 {np.percentile(e, 90):7.2f} m | "
                    f"localization MAE {loc.mean():7.2f} median transit {np.median(loc):6.2f} | straightest 10% {loc[strt].mean():7.2f}, "
                    f"other 90% {loc[~strt].mean():6.2f}")
        print(rows[-1], flush=True)
    loc = localize(model, D, own, n, ym, ys, D["SP"])
    print(f"  {'true positions':30s} localization MAE {loc.mean():7.2f} median transit {np.median(loc):6.2f}   (total {time.time() - t0:.0f} s)")
    os.makedirs(os.path.dirname(A.out), exist_ok=True)
    np.savez_compressed(A.out, **save)


if __name__ == "__main__":
    main()
