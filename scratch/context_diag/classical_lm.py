"""Joint robust least squares for sensor calibration with the slant-range model (importable copy of the
calibration in geo_classical_env.py, for the synthetic pilot, 19 Nov 2026).
R = s * sqrt(h^2 + dz^2): fits s, dz and the sensor positions from calibration points with known
source positions; three scales x two depths, linear start (exact in dz for a given scale), per-sensor
mirror check, Huber 3 m.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "eval"))
from b3_classical import est_sensors  # noqa: E402

S_LO, S_HI, DZ_LO, DZ_HI = 1500 / 1560, 1500 / 1450, 0.0, 150.0


def rho(e, d):
    a = np.abs(e); return np.where(a <= d, 0.5 * e ** 2, d * (a - 0.5 * d))


def calib_lm(Pc, Rc, s, dz, G, fix_env=False, iters=80, d=3.0):
    M, n, S = Rc.shape; nE = 0 if fix_env else 2; K = nE + 2 * S
    lam = np.full(M, 1e-2)

    def resid(s, dz, G):
        diff = Pc[:, :, None, :] - G[:, None, :, :]
        Dd = np.sqrt((diff ** 2).sum(-1) + dz[:, None, None] ** 2) + 1e-9
        e = s[:, None, None] * Dd - Rc
        return e, Dd, diff, rho(e, d).sum((1, 2))

    e, Dd, diff, f = resid(s, dz, G)
    for _ in range(iters):
        J = np.zeros((M, n, S, K))
        if not fix_env:
            J[..., 0] = Dd; J[..., 1] = s[:, None, None] * dz[:, None, None] / Dd
        g = -s[:, None, None, None] * diff / Dd[..., None]
        for j in range(S):
            J[:, :, j, nE + 2 * j:nE + 2 * j + 2] = g[:, :, j]
        J = J.reshape(M, n * S, K); ee = e.reshape(M, n * S)
        w = np.minimum(1.0, d / np.maximum(np.abs(ee), 1e-9))
        H = np.einsum("mr,mri,mrj->mij", w, J, J); gr = np.einsum("mr,mri,mr->mi", w, J, ee)
        H = H + lam[:, None, None] * (np.diagonal(H, axis1=1, axis2=2)[:, :, None] * np.eye(K)[None] + 1e-9 * np.eye(K)[None])
        step = -np.linalg.solve(H, gr[..., None])[..., 0]
        sn, dzn = s, dz
        if not fix_env:
            sn = np.clip(s + step[:, 0], S_LO, S_HI); dzn = np.clip(dz + step[:, 1], DZ_LO, DZ_HI)
        Gn = G + step[:, nE:].reshape(M, S, 2)
        en, Dn, dn, fn = resid(sn, dzn, Gn)
        b = fn < f
        s = np.where(b, sn, s); dz = np.where(b, dzn, dz); G = np.where(b[:, None, None], Gn, G)
        e = np.where(b[:, None, None], en, e); Dd = np.where(b[:, None, None], Dn, Dd)
        diff = np.where(b[:, None, None, None], dn, diff); f = np.where(b, fn, f)
        lam = np.where(b, lam * 0.3, lam * 10.0).clip(1e-7, 1e7)
    return s, dz, G, f


def sensor_cost(Pc, Rc, s, dz, G, d=3.0):
    diff = Pc[:, :, None, :] - G[:, None, :, :]
    e = s[:, None, None] * np.sqrt((diff ** 2).sum(-1) + dz[:, None, None] ** 2) - Rc
    return rho(e, d).sum(1)


def calibrate(Pc, Rc, chunk=400, d=3.0):
    """Pc (M, n, 2) known source positions, Rc (M, n, S) peak ranges -> s, dz (M,), G (M, S, 2)."""
    M, n, S = Rc.shape
    out_s, out_dz, out_G = np.empty(M), np.empty(M), np.empty((M, S, 2))
    for a in range(0, M, chunk):
        sl = slice(a, min(a + chunk, M)); m = sl.stop - sl.start; P, R = Pc[sl], Rc[sl]
        best = None
        for s0v in (1500 / 1475, 1500 / 1505, 1500 / 1535):
            for dz0v in (40.0, 90.0):
                s0, dz0 = np.full(m, s0v), np.full(m, dz0v)
                G0 = np.stack([est_sensors(P[i], R[i] / s0[i]) for i in range(m)])
                s, dz, G, f = calib_lm(P, R, s0, dz0, G0, d=d)
                c = P.mean(1); _, _, Vh = np.linalg.svd(P - c[:, None], full_matrices=False); u = Vh[:, 0]
                r = G - c[:, None]; Gm = c[:, None] + 2 * (r * u[:, None]).sum(-1, keepdims=True) * u[:, None] - r
                Gm = calib_lm(P, R, s, dz, Gm, fix_env=True, d=d)[2]
                k = sensor_cost(P, R, s, dz, Gm, d) < sensor_cost(P, R, s, dz, G, d)
                if k.any():
                    sm, dzm, Gm2, fm = calib_lm(P, R, s, dz, np.where(k[..., None], Gm, G), d=d)
                    bb = fm < f; s = np.where(bb, sm, s); dz = np.where(bb, dzm, dz); G = np.where(bb[:, None, None], Gm2, G); f = np.where(bb, fm, f)
                if best is None:
                    best = [s, dz, G, f]
                else:
                    kk = f < best[3]
                    best = [np.where(kk, s, best[0]), np.where(kk, dz, best[1]), np.where(kk[:, None, None], G, best[2]), np.where(kk, f, best[3])]
        out_s[sl], out_dz[sl], out_G[sl] = best[:3]
    return out_s, out_dz, out_G


# --------------------------------------------------------------------------------------------------- #
# Errors-in-variables calibration (20 Nov 2026, notes 13.22): the calibration positions are GPS readings
# with a known per-axis error sd_p, so the true positions Q are unknowns tied to the readings P by a
# Gaussian prior. Cost (in range metres):  sum_ij rho(s * sqrt(|Q_i - G_j|^2 + dz^2) - R_ij)
#                                        + 1/2 * (sd_r / sd_p)^2 * sum_i |Q_i - P_i|^2
# (sd_r = range-noise sd, 1.85 m from the training data). Robust LM from the plain least-squares solution;
# fix_env keeps s, dz at their start values (environment known).
# --------------------------------------------------------------------------------------------------- #
def calib_lm_eiv(P, Rc, s, dz, G, sd_p, sd_r=1.85, fix_env=False, iters=80, d=3.0, fix_G=False, W=None):
    # fix_G (opt-in, 21 Nov 2026): sensor positions known (pinned layout, chirp B2), only s, dz and Q fitted;
    # W (M, S) optional 0/1 sensor weights (lost sensors).
    M, n, S = Rc.shape; nE = 0 if fix_env else 2; nG = 0 if fix_G else 2 * S; K = nE + nG + 2 * n; w = sd_r / sd_p
    Q = P.copy(); lam = np.full(M, 1e-2)
    Wk = np.ones((M, 1, S)) if W is None else np.asarray(W, dtype=np.float64)[:, None, :]

    def resid(s, dz, G, Q):
        diff = Q[:, :, None, :] - G[:, None, :, :]
        Dd = np.sqrt((diff ** 2).sum(-1) + dz[:, None, None] ** 2) + 1e-9
        e = s[:, None, None] * Dd - Rc
        q = w * (Q - P)
        return e, Dd, diff, q, (Wk * rho(e, d)).sum((1, 2)) + 0.5 * (q ** 2).sum((1, 2))

    e, Dd, diff, q, f = resid(s, dz, G, Q)
    for _ in range(iters):
        J = np.zeros((M, n, S, K))
        if not fix_env:
            J[..., 0] = Dd; J[..., 1] = s[:, None, None] * dz[:, None, None] / Dd
        g = s[:, None, None, None] * diff / Dd[..., None]                     # d e / d Q_i = +g, d e / d G_j = -g
        if not fix_G:
            for j in range(S):
                J[:, :, j, nE + 2 * j:nE + 2 * j + 2] = -g[:, :, j]
        for i in range(n):
            J[:, i, :, nE + nG + 2 * i:nE + nG + 2 * i + 2] = g[:, i]
        J = J.reshape(M, n * S, K); ee = e.reshape(M, n * S)
        wr = np.minimum(1.0, d / np.maximum(np.abs(ee), 1e-9))                # Huber IRLS weights
        wr = wr * np.broadcast_to(Wk, (M, n, S)).reshape(M, n * S)
        Jw = J * wr[..., None]; H = Jw.transpose(0, 2, 1) @ J; gr = (Jw * ee[..., None]).sum(1)   # batched BLAS
        qi = np.arange(nE + nG, K)                                            # prior rows: identity * w
        H[:, qi, qi] += w ** 2; gr[:, qi] += w * q.reshape(M, 2 * n)
        H = H + lam[:, None, None] * (np.diagonal(H, axis1=1, axis2=2)[:, :, None] * np.eye(K)[None] + 1e-9 * np.eye(K)[None])
        step = -np.linalg.solve(H, gr[..., None])[..., 0]
        sn, dzn = s, dz
        if not fix_env:
            sn = np.clip(s + step[:, 0], S_LO, S_HI); dzn = np.clip(dz + step[:, 1], DZ_LO, DZ_HI)
        Gn = G if fix_G else G + step[:, nE:nE + nG].reshape(M, S, 2); Qn = Q + step[:, nE + nG:].reshape(M, n, 2)
        en, Dn, dn, qn, fn = resid(sn, dzn, Gn, Qn)
        b = fn < f
        s = np.where(b, sn, s); dz = np.where(b, dzn, dz); G = np.where(b[:, None, None], Gn, G); Q = np.where(b[:, None, None], Qn, Q)
        e = np.where(b[:, None, None], en, e); Dd = np.where(b[:, None, None], Dn, Dd); diff = np.where(b[:, None, None, None], dn, diff)
        q = np.where(b[:, None, None], qn, q); f = np.where(b, fn, f)
        lam = np.where(b, lam * 0.3, lam * 10.0).clip(1e-7, 1e7)
    return s, dz, G, Q, f


def calibrate_eiv(P, Rc, sd_p, s0, dz0, G0, sd_r=1.85, fix_env=False, chunk=200, d=3.0):
    """Errors-in-variables refinement of a least-squares calibration (s0, dz0, G0 from calibrate() on the
    noisy readings P). Returns s, dz (M,), G (M, S, 2), Q (M, n, 2) estimated true calibration positions."""
    M, n, S = Rc.shape
    out = [np.empty(M), np.empty(M), np.empty((M, S, 2)), np.empty((M, n, 2))]
    for a in range(0, M, chunk):
        sl = slice(a, min(a + chunk, M))
        r = calib_lm_eiv(P[sl], Rc[sl], s0[sl].copy(), dz0[sl].copy(), G0[sl].copy(), sd_p, sd_r, fix_env, d=d)
        for k in range(4):
            out[k][sl] = r[k]
    return tuple(out)
