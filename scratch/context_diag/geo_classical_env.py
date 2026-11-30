"""Physics-based classical calibration for B3-env (random layouts x varying environments, chirp).

On B3-env the peak range follows R = s * sqrt(h^2 + dz^2) with s = 1500 / c (the processing
assumes 1500 m/s) and dz = water depth - receiver height (source at the surface): against that
model the error is -0.2 +- 1.9 m at every range (physics check, 18 Nov 2026), so the environment
enters the ranges through two numbers per deployment. The classical method is told neither the
layout nor the environment. From the first n points of ANOTHER transit of the deployment (known
source positions) it fits jointly, by robust Levenberg-Marquardt (Huber 3 m):
    the scale s, the vertical offset dz and the 10 sensor positions (22 unknowns),
started from the linear sensor solution (exact in dz for a given s) at three scales and the
best final cost kept. Targets are then trilaterated with the slant model and the fitted s, dz.
References: true positions with (s, dz) fitted from the calibration; true positions and true
environment (the ranging floor); positions fitted with the true environment.
Opt-in --self-donor (20 Nov 2026): same-transit fallback, each transit is calibrated on its own first n
points and scored on the points after them.
Opt-in --eval-protocol (21 Nov 2026, notes 13.29): the transits, donors and GPS-noise draws of
eval_calibration.py (load_pool + pairs, eval seeds, cap_traj 6, chunks of 64, noise rng [es, 7777, k]),
so the classical errors pair transit by transit with the learned models' --save-per-transit output;
--save-per-transit <npz> writes variant, n, eval_seed, gid, traj, mae (mean over the 50 target points).
Opt-in --drop k (24 Nov 2026, with --eval-protocol): k sensors lost per transit, the same sensors as
eval_calibration.py --drop k (torch generator seeded 1000 * eval seed + chunk start, per chunk of --batch
transits); the lost sensors get zero weight in the calibration, the linear start and the localization (exact
labels only: no EIV variants).
Opt-in --box <prm.json> (24 Nov 2026, notes 13.31): quantization-aware variants <variant>_box of every variant run
(quant_lik.py: the peak ranges are matched-filter tap indices on a 4.99 m grid, so the range error is uniform over
one cell, not Gaussian; noise model fitted on training data). Started from the least-squares calibration:
--box-iters rounds of (each sensor's position = its posterior mean under the box likelihood given the calibration
points; the environment = its box posterior mean given the sensors, when fitted); with GPS noise (the _eiv
variants) the calibration positions are refined too (posterior under the box likelihood and the N(reading,
label_noise^2) prior). Targets: box-likelihood posterior mean, the sensors' posterior sd added to the range
uncertainty. Workers: QL_PROCS environment variable.
Usage: geo_classical_env.py --data-dir <B3-env geometry_split> --raw <hermite_distinct> [--n 40]
"""
import argparse, glob, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402
from b3_classical import est_sensors, trilaterate  # noqa: E402
from classical_lm import calibrate_eiv  # noqa: E402
from quant_lik import Table, load_prm, box_localize, box_env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True); ap.add_argument("--raw", default=None)
ap.add_argument("--n", type=int, nargs="+", default=[40]); ap.add_argument("--max-gids", type=int, default=200)
ap.add_argument("--huber", type=float, default=3.0)
ap.add_argument("--label-noise", type=float, default=0.0,
                help="sd [m] per axis of a GPS-like error on the calibration points' positions")
ap.add_argument("--fixed-env", default=None,
                help="'c,dz' for a dataset with one environment (B3: 1500,49) instead of the manifests")
ap.add_argument("--self-donor", action="store_true", help="calibrate each transit on its own first n points; score the points after them")
ap.add_argument("--save", default=None, help="npz with the fitted sensor positions, scale and depth per transit and variant")
ap.add_argument("--variants", default="true_pos,true_env,full",
                help="comma list of: true_pos (positions given, environment fitted), true_env "
                     "(positions fitted, environment given), full (both fitted); with --label-noise also "
                     "true_env_eiv / full_eiv: errors-in-variables refinement of those (calibration positions "
                     "as unknowns with a N(GPS reading, label_noise^2) prior, classical_lm.calibrate_eiv)")
ap.add_argument("--eval-protocol", action="store_true", help="eval_calibration.py's transits, donors and noise draws")
ap.add_argument("--eval-seeds", default="0"); ap.add_argument("--cap-traj", type=int, default=6); ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--save-per-transit", default=None)
ap.add_argument("--drop", type=int, default=0, help="sensors lost per transit (with --eval-protocol; eval_calibration's draws)")
ap.add_argument("--box", default=None, help="quant_lik noise parameters (json): add the quantization-aware <variant>_box")
ap.add_argument("--box-iters", type=int, default=2)
A = ap.parse_args(); t0 = time.time()
EXTRAS = np.round(np.r_[np.arange(0.0, 3.0, 0.05), np.arange(3.0, 8.001, 0.25)], 3)
LIK = Table(load_prm(A.box), EXTRAS) if A.box else None
if A.drop and not A.eval_protocol:
    raise SystemExit("--drop needs --eval-protocol (the learned models' lost sensors)")
if A.drop and A.label_noise > 0:
    raise SystemExit("--drop is for exact labels only (no EIV with lost sensors)")
if A.eval_protocol and A.self_donor:
    raise SystemExit("--eval-protocol does not combine with --self-donor here")
S_LO, S_HI, DZ_LO, DZ_HI = 1500 / 1560, 1500 / 1450, 0.0, 150.0     # loose physical box

if A.eval_protocol:
    from eval_calibration import load_pool, pairs  # noqa: E402
    by_gid = load_pool(A.data_dir, max(15, A.cap_traj * 3))
    PR = [(es, g, tg, dn) for es in (int(z) for z in A.eval_seeds.split(",")) for g, tg, dn in pairs(by_gid, A.cap_traj, es)]
    del by_gid
    D = {"gid": np.array([g for _, g, _, _ in PR])}
    ES = np.array([es for es, _, _, _ in PR]); TRJ = np.array([tg["traj"] for _, _, tg, _ in PR])
    X = np.stack([tg["X"] for _, _, tg, _ in PR]).astype(np.float64); Y = np.stack([tg["y"][:, :2] for _, _, tg, _ in PR]).astype(np.float64)
    SPt = np.stack([tg["sp"][:, :2] for _, _, tg, _ in PR]).astype(np.float64)
    N, P, S = X.shape[0], X.shape[1], SPt.shape[1]
    Yd = np.stack([dn["y"][:, :2] for _, _, _, dn in PR]).astype(np.float64)
    Rd = np.stack([dn["X"] for _, _, _, dn in PR])[..., S:2 * S].astype(np.float64) * 1000
    del PR
    own = None
else:
    D = C.load(A.data_dir, ["val", "test"], A.max_gids); own, _ = C.donors(D)
    if A.self_donor:
        own = np.arange(len(D["gid"]))
    N, P, S = D["X"].shape[0], D["X"].shape[1], D["SP"].shape[1]
    X = D["X"].double().numpy(); Y = D["Y"][..., :2].double().numpy(); SPt = D["SP"][..., :2].double().numpy()
R = X[..., S:2 * S] * 1000                                                    # (N, P, S) peak ranges
MASK = np.ones((N, S), bool)                                                  # present sensors (--drop)
if A.drop:   # eval_calibration.py's draws: per eval seed, per chunk of --batch transits
    import torch as _t
    for es in np.unique(ES):
        idx = np.flatnonzero(ES == es)
        for k in range(0, len(idx), A.batch):
            ch = idx[k:k + A.batch]
            gen = _t.Generator().manual_seed(1000 * int(es) + k)
            MASK[ch] = (_t.rand(len(ch), S, generator=gen).argsort(1) >= A.drop).numpy()
if A.fixed_env:
    c0, dz0 = (float(v) for v in A.fixed_env.split(","))
    s_true, dz_true = np.full(N, 1500.0 / c0), np.full(N, dz0)
else:
    envs = {}
    for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
        envs.update(pickle.load(open(f, "rb"))["environments"])
    s_true = np.array([1500.0 / envs[g]["c"] for g in D["gid"]]); dz_true = np.array([envs[g]["h0"] - envs[g]["hr0"] for g in D["gid"]])
VAR = A.variants.split(",")
print(f"[geo_classical_env] {N} transits, {len(set(D['gid']))} deployments; layout and environment hidden; "
      f"Huber {A.huber} m; calibration-label noise {A.label_noise} m per axis; variants {VAR}"
      + (f"; {A.drop} sensors lost per transit" if A.drop else ""), flush=True)


def rho(e, d):
    a = np.abs(e); return np.where(a <= d, 0.5 * e ** 2, d * (a - 0.5 * d))


def calib_lm(Pc, Rc, s, dz, G, fix_env=False, fix_pos=False, iters=80, d=A.huber, msk=None):
    """Joint robust LM. Pc (M, n, 2) sources, Rc (M, n, S) ranges, s/dz (M,), G (M, S, 2); msk (M, S) present sensors."""
    M, n, _ = Pc.shape; nG = 0 if fix_pos else 2 * S; nE = 0 if fix_env else 2; K = nE + nG
    lam = np.full(M, 1e-2)
    mw = np.ones((M, 1, S)) if msk is None else msk[:, None, :].astype(float)

    def resid(s, dz, G):
        diff = Pc[:, :, None, :] - G[:, None, :, :]                           # (M, n, S, 2)
        Dd = np.sqrt((diff ** 2).sum(-1) + dz[:, None, None] ** 2) + 1e-9
        e = s[:, None, None] * Dd - Rc
        return e, Dd, diff, (rho(e, d) * mw).sum((1, 2))

    e, Dd, diff, f = resid(s, dz, G)
    for _ in range(iters):
        J = np.zeros((M, n, S, K))
        if not fix_env:
            J[..., 0] = Dd; J[..., 1] = s[:, None, None] * dz[:, None, None] / Dd
        if not fix_pos:
            g = -s[:, None, None, None] * diff / Dd[..., None]                  # d e / d G_j (M, n, S, 2)
            for j in range(S):
                J[:, :, j, nE + 2 * j:nE + 2 * j + 2] = g[:, :, j]
        J = J.reshape(M, n * S, K); ee = e.reshape(M, n * S)
        w = np.minimum(1.0, d / np.maximum(np.abs(ee), 1e-9)) * np.broadcast_to(mw, (M, n, S)).reshape(M, n * S)
        H = np.einsum("mr,mri,mrj->mij", w, J, J); gr = np.einsum("mr,mri,mr->mi", w, J, ee)
        H = H + lam[:, None, None] * (np.diagonal(H, axis1=1, axis2=2)[:, :, None] * np.eye(K)[None] + 1e-9 * np.eye(K)[None])
        step = -np.linalg.solve(H, gr[..., None])[..., 0]
        sn, dzn, Gn = s, dz, G
        if not fix_env:
            sn = np.clip(s + step[:, 0], S_LO, S_HI); dzn = np.clip(dz + step[:, 1], DZ_LO, DZ_HI)
        if not fix_pos:
            Gn = G + step[:, nE:].reshape(M, S, 2)
        en, Dn, dn, fn = resid(sn, dzn, Gn)
        b = fn < f
        s = np.where(b, sn, s); dz = np.where(b, dzn, dz); G = np.where(b[:, None, None], Gn, G)
        e = np.where(b[:, None, None], en, e); Dd = np.where(b[:, None, None], Dn, Dd)
        diff = np.where(b[:, None, None, None], dn, diff); f = np.where(b, fn, f)
        lam = np.where(b, lam * 0.3, lam * 10.0).clip(1e-7, 1e7)
    return s, dz, G, f


def sensor_cost(Pc, Rc, s, dz, G, d=A.huber):
    diff = Pc[:, :, None, :] - G[:, None, :, :]
    e = s[:, None, None] * np.sqrt((diff ** 2).sum(-1) + dz[:, None, None] ** 2) - Rc
    return rho(e, d).sum(1)                                                     # (M, S)


def calibrate(Pc, Rc, s_fix=None, dz_fix=None, G_fix=None, chunk=400):
    """Returns s, dz, G per transit. Fixed quantities are passed as arrays. Lost sensors (MASK) carry no weight."""
    M = len(Pc); out_s, out_dz, out_G = np.empty(M), np.empty(M), np.empty((M, S, 2))
    for a in range(0, M, chunk):
        sl = slice(a, min(a + chunk, M)); m = sl.stop - sl.start
        best = None
        if s_fix is not None:
            starts = [(s_fix[sl], dz_fix[sl])]
        else:
            starts = [(np.full(m, s0), np.full(m, dz0)) for s0 in (1500 / 1475, 1500 / 1505, 1500 / 1535) for dz0 in (40.0, 90.0)]
        for s0, dz0 in starts:
            if G_fix is not None:
                G0 = G_fix[sl]
            else:   # linear sensor solution, exact in dz for a given scale
                G0 = np.stack([est_sensors(Pc[sl][i], Rc[sl][i] / s0[i]) for i in range(m)])
            s, dz, G, f = calib_lm(Pc[sl], Rc[sl], s0, dz0, G0, fix_env=s_fix is not None, fix_pos=G_fix is not None, msk=MASK[sl])
            if G_fix is None:   # each sensor's mirror image across the calibration track, kept per sensor if better
                c = Pc[sl].mean(1); _, _, Vh = np.linalg.svd(Pc[sl] - c[:, None], full_matrices=False); u = Vh[:, 0]
                r = G - c[:, None]; Gm = c[:, None] + 2 * (r * u[:, None]).sum(-1, keepdims=True) * u[:, None] - r
                Gm = calib_lm(Pc[sl], Rc[sl], s, dz, Gm, fix_env=True, msk=MASK[sl])[2]
                k = sensor_cost(Pc[sl], Rc[sl], s, dz, Gm) < sensor_cost(Pc[sl], Rc[sl], s, dz, G)
                if k.any():
                    sm, dzm, Gm, fm = calib_lm(Pc[sl], Rc[sl], s, dz, np.where(k[..., None], Gm, G), fix_env=s_fix is not None, msk=MASK[sl])
                    b = fm < f; s = np.where(b, sm, s); dz = np.where(b, dzm, dz); G = np.where(b[:, None, None], Gm, G); f = np.where(b, fm, f)
            if best is None:
                best = [s, dz, G, f]
            else:
                k = f < best[3]
                best = [np.where(k, s, best[0]), np.where(k, dz, best[1]), np.where(k[:, None, None], G, best[2]), np.where(k, f, best[3])]
        out_s[sl], out_dz[sl], out_G[sl] = best[:3]
    return out_s, out_dz, out_G


def localize(G, s, dz, iters=40, d=A.huber, chunk=200, ret=False):
    """Slant-model robust trilateration of all P points of every transit; returns the errors (N, P) [and estimates]."""
    err = np.empty((N, P)); est = np.empty((N, P, 2))
    for a in range(0, N, chunk):
        sl = slice(a, min(a + chunk, N)); m = sl.stop - sl.start
        Gm = np.repeat(G[sl][:, None], P, 1).reshape(m * P, S, 2)
        Rm = R[sl].reshape(m * P, S); sm = np.repeat(s[sl], P); dzm = np.repeat(dz[sl], P)
        hr = np.sqrt(np.maximum((Rm / sm[:, None]) ** 2 - dzm[:, None] ** 2, 1.0))
        Mm = np.repeat(MASK[sl], P, 0).astype(float)                            # (m * P, S) present sensors
        lin = np.concatenate([trilaterate(G[sl][i][MASK[sl][i]], hr[i * P:(i + 1) * P][:, MASK[sl][i]]) for i in range(m)])
        best, bf = None, None
        for x0 in (lin, Gm.mean(1)):
            x = x0.copy(); lam = np.full(len(x), 1e-2)

            def cost(x):
                df = x[:, None] - Gm; Dd = np.sqrt((df ** 2).sum(-1) + dzm[:, None] ** 2) + 1e-9
                e = sm[:, None] * Dd - Rm
                return (rho(e, d) * Mm).sum(1), df, Dd, e
            f, df, Dd, e = cost(x)
            for _ in range(iters):
                J = sm[:, None, None] * df / Dd[..., None]
                w = np.minimum(1.0, d / np.maximum(np.abs(e), 1e-9)) * Mm
                H = np.einsum("mk,mki,mkj->mij", w, J, J); g = np.einsum("mk,mki,mk->mi", w, J, e)
                H = H + lam[:, None, None] * (np.trace(H, axis1=1, axis2=2)[:, None, None] / 2 * np.eye(2)[None] + 1e-6 * np.eye(2)[None])
                xn = x - np.linalg.solve(H, g[..., None])[..., 0]
                fn, dfn, Dn, en = cost(xn); b = fn < f
                x = np.where(b[:, None], xn, x); f = np.where(b, fn, f); df = np.where(b[:, None, None], dfn, df)
                Dd = np.where(b[:, None], Dn, Dd); e = np.where(b[:, None], en, e)
                lam = np.where(b, lam * 0.3, lam * 10.0).clip(1e-6, 1e6)
            if best is None:
                best, bf = x, f
            else:
                k = f < bf; best = np.where(k[:, None], x, best); bf = np.where(k, f, bf)
        err[sl] = np.linalg.norm(best.reshape(m, P, 2) - Y[sl], axis=-1); est[sl] = best.reshape(m, P, 2)
    return (err, est) if ret else err


def _kx(s, v, v2=None):
    """Table sd indices of the added range uncertainty from posterior position variances (trace, m^2): v (M, X) one
    side (sensors or calibration points); with v2 (M, Y) the other side too, combined per pair -> (M, Y, X)."""
    var = np.maximum(v, 0.0) / 2 if v2 is None else np.maximum(v, 0.0)[:, None, :] / 2 + np.maximum(v2, 0.0)[:, :, None] / 2
    sc = s[:, None] if v2 is None else s[:, None, None]
    return LIK.nearest(np.clip(sc * np.sqrt(var), 0.0, EXTRAS[-1]))


def box_sensors(Pc, Rc, s, dz, G0, vQ=None):
    """Each sensor's posterior mean / variance under the box likelihood given the calibration positions Pc (M, n, 2)
    and ranges Rc (M, n, S), started from G0 (M, S, 2); vQ (M, n) optional posterior variance of the calibration
    positions (errors in variables), added to the range uncertainty."""
    M, n, _ = Pc.shape
    k = None if vQ is None else np.repeat(_kx(s, vQ)[:, None], S, 1).reshape(M * S, n)
    g, v = box_localize(np.repeat(Pc[:, None], S, 1).reshape(M * S, n, 2), np.ones((M * S, n)),
                        Rc.transpose(0, 2, 1).reshape(M * S, n), np.repeat(s, S), np.repeat(dz, S), G0.reshape(-1, 2), LIK,
                        k=k, chunk=64)
    return g.reshape(M, S, 2), v.reshape(M, S)


def box_calibrate(Pc, Rc, s, dz, G, fix_env, fix_pos=False, sd_p=None, msk=None):
    """Box-likelihood refinement of a least-squares calibration. sd_p: GPS sd (errors in variables: the
    calibration positions are refined too, with the N(reading, sd_p^2) prior). Returns s, dz, G, vG."""
    M, n, _ = Pc.shape; msk = np.ones((M, S), bool) if msk is None else msk
    Q = Pc.copy(); vG = np.zeros((M, S)); vQ = np.full((M, n), 2.0 * sd_p ** 2) if sd_p else None

    def upd_Q(Q):
        q, v = box_localize(np.repeat(G[:, None], n, 1).reshape(-1, S, 2), np.repeat(msk[:, None], n, 1).reshape(-1, S).astype(float),
                            Rc.reshape(-1, S), np.repeat(s, n), np.repeat(dz, n), Q.reshape(-1, 2), LIK,
                            k=np.repeat(_kx(s, vG)[:, None], n, 1).reshape(-1, S), prior=(Pc.reshape(-1, 2), np.full(M * n, sd_p)))
        return q.reshape(M, n, 2), v.reshape(M, n)
    for _ in range(A.box_iters):
        if sd_p:
            Q, vQ = upd_Q(Q)
        if not fix_pos:
            G, vG = box_sensors(Q, Rc, s, dz, G, vQ)
        if not fix_env:
            k = _kx(s, vG) if vQ is None else _kx(s, vG, vQ)
            c, dz, _, _ = box_env(Q, Rc, G, msk.astype(float), 1500 / s, dz, LIK, k=k); s = 1500 / c
    if not fix_pos and (sd_p or not fix_env):
        if sd_p:
            Q, vQ = upd_Q(Q)
        G, vG = box_sensors(Q, Rc, s, dz, G, vQ)
    return s, dz, G, vG


def box_errors(G, vG, s, dz):
    """Box-likelihood localization of every target point, started from the least-squares estimate with the same
    calibration; the sensors' posterior sd enters as added range uncertainty."""
    _, x0 = localize(G, s, dz, ret=True)
    xb, _ = box_localize(np.repeat(G[:, None], P, 1).reshape(N * P, S, 2), np.repeat(MASK[:, None], P, 1).reshape(N * P, S).astype(float),
                         R.reshape(N * P, S), np.repeat(s, P), np.repeat(dz, P), x0.reshape(-1, 2), LIK,
                         k=np.repeat(_kx(s, vG)[:, None], P, 1).reshape(N * P, S))
    return np.linalg.norm(xb.reshape(N, P, 2) - Y, axis=-1)


PT = {"variant": [], "n": [], "eval_seed": [], "gid": [], "traj": [], "mae": []}


def report(name, s, dz, G, t1, first=0, key=None, n=None, err=None):
    loc = (localize(G, s, dz) if err is None else err)[:, first:].mean(1)
    if key is not None and A.eval_protocol:
        PT["variant"] += [key] * N; PT["n"] += [n] * N; PT["eval_seed"] += ES.tolist(); PT["gid"] += D["gid"].tolist()
        PT["traj"] += TRJ.tolist(); PT["mae"] += loc.tolist()
    e = np.linalg.norm(G - SPt, axis=-1)[MASK]                                  # present sensors
    print(f"  {name:44s} sensor error median {np.median(e):6.2f} p90 {np.percentile(e, 90):6.2f} | "
          f"c error median {np.median(np.abs(1500 / s - 1500 / s_true)):5.1f} m/s | dz error median {np.median(np.abs(dz - dz_true)):5.1f} m | "
          f"localization MAE {loc.mean():6.2f} median transit {np.median(loc):5.2f}  ({time.time() - t1:.0f} s)", flush=True)


err_floor = localize(SPt, s_true, dz_true); loc = err_floor.mean(1)
print(f"  reference: true positions, true environment (ranging floor)  localization MAE {loc.mean():6.2f} median transit {np.median(loc):5.2f}", flush=True)
if A.box:
    loc = box_errors(SPt, np.zeros((N, S)), s_true, dz_true).mean(1)
    print(f"  reference: true positions, true environment, box likelihood    localization MAE {loc.mean():6.2f} median transit {np.median(loc):5.2f}", flush=True)
SAVE = {"gid": D["gid"], "own": own}
for n in A.n:
    if A.eval_protocol:
        Pc, Rc = Yd[:, :n].copy(), Rd[:, :n]
        if A.label_noise > 0:   # eval_calibration.py's draws: per eval seed, per chunk of --batch transits
            for es in np.unique(ES):
                idx = np.flatnonzero(ES == es)
                for k in range(0, len(idx), A.batch):
                    ch = idx[k:k + A.batch]
                    Pc[ch] += np.random.default_rng([int(es), 7777, k]).normal(0.0, A.label_noise, (len(ch), n, 2))
    else:
        Pc, Rc = Y[own, :n], R[own, :n]
        if A.label_noise > 0:
            Pc = Pc + np.random.default_rng([n, 7777]).normal(0.0, A.label_noise, Pc.shape)
    first = n if A.self_donor else 0
    print(f" n = {n} calibration points (" + (f"first points of the SAME transit; scored on points {n + 1}-{P}, ranging floor there "
          f"{err_floor[:, n:].mean():.2f}" if A.self_donor else "first points of another transit of the deployment") + ")", flush=True)
    if "true_pos" in VAR:
        t1 = time.time(); s, dz, G = calibrate(Pc, Rc, G_fix=SPt)
        report("true positions, environment fitted", s, dz, G, t1, first, "true_pos", n)
        if A.box:
            t1 = time.time(); s, dz, G, vG = box_calibrate(Pc, Rc, s, dz, G, fix_env=False, fix_pos=True, msk=MASK)
            report("  box (quantization-aware)", s, dz, G, t1, first, "true_pos_box", n, box_errors(G, vG, s, dz))
    if "true_env" in VAR:
        t1 = time.time(); s, dz, G = calibrate(Pc, Rc, s_fix=s_true, dz_fix=dz_true)
        report("positions fitted, true environment", s, dz, G, t1, first, "true_env", n)
        SAVE.update({f"true_env_n{n}_G": G})   # --save (26 Nov 2026: B3 failure diagnostic)
        if A.box:
            t1 = time.time(); sb, dzb, Gb, vG = box_calibrate(Pc, Rc, s, dz, G, fix_env=True, msk=MASK)
            report("  box (quantization-aware)", sb, dzb, Gb, t1, first, "true_env_box", n, box_errors(Gb, vG, sb, dzb))
        if "true_env_eiv" in VAR and A.label_noise > 0:
            t1 = time.time(); s, dz, G, _ = calibrate_eiv(Pc, Rc, A.label_noise, s, dz, G, fix_env=True, d=A.huber)
            report("  + errors-in-variables (GPS sd known)", s, dz, G, t1, first, "true_env_eiv", n)
            if A.box:
                t1 = time.time(); sb, dzb, Gb, vG = box_calibrate(Pc, Rc, s, dz, G, fix_env=True, sd_p=A.label_noise, msk=MASK)
                report("  box errors-in-variables", sb, dzb, Gb, t1, first, "true_env_eiv_box", n, box_errors(Gb, vG, sb, dzb))
    if "full" in VAR:
        t1 = time.time(); s, dz, G = calibrate(Pc, Rc)
        report("FULLY CLASSICAL: positions and environment fitted", s, dz, G, t1, first, "full", n)
        SAVE.update({f"full_n{n}_G": G, f"full_n{n}_s": s, f"full_n{n}_dz": dz})
        if A.box:
            t1 = time.time(); sb, dzb, Gb, vG = box_calibrate(Pc, Rc, s, dz, G, fix_env=False, msk=MASK)
            report("  box (quantization-aware)", sb, dzb, Gb, t1, first, "full_box", n, box_errors(Gb, vG, sb, dzb))
        if "full_eiv" in VAR and A.label_noise > 0:
            t1 = time.time(); s, dz, G, _ = calibrate_eiv(Pc, Rc, A.label_noise, s, dz, G, d=A.huber)
            report("  + errors-in-variables (GPS sd known)", s, dz, G, t1, first, "full_eiv", n)
            if A.box:
                t1 = time.time(); sb, dzb, Gb, vG = box_calibrate(Pc, Rc, s, dz, G, fix_env=False, sd_p=A.label_noise, msk=MASK)
                report("  box errors-in-variables", sb, dzb, Gb, t1, first, "full_eiv_box", n, box_errors(Gb, vG, sb, dzb))
            SAVE.update({f"eiv_n{n}_G": G, f"eiv_n{n}_s": s, f"eiv_n{n}_dz": dz})
if A.save:
    np.savez_compressed(A.save, **SAVE); print(f"saved {A.save}", flush=True)
if A.save_per_transit:
    np.savez_compressed(A.save_per_transit, drop=np.full(len(PT["mae"]), A.drop, int), **{k: np.array(v) for k, v in PT.items()})
    print(f"saved {A.save_per_transit}", flush=True)
