"""Quantization-aware range likelihood for the chirp benchmarks (24 Nov 2026, notes 13.31, open issue 5).

The chirp peak range is a matched-filter tap index: R = cell * round((r + delta(r) + nu) / cell), with
cell = 1500 / (601 x 0.5 Hz) = 4.9917 m, r = s x slant range the noise-free range, delta(r) a small
range-dependent shift (+0.25 m near, -0.3 m far on the training data) and nu a small Gaussian jitter that
softens the cell edges; about 0.1-0.3% of the ranges fall in a neighbouring cell or further (multipath).
So the error e = R - r is
    e = u + delta(r) + nu,  u ~ U(-cell/2, cell/2),  nu ~ N(0, sigma^2)          (probability 1 - eps)
    e ~ U(-L, L)                                                                (probability eps, outliers)
    p(e | r) = (1 - eps) [Phi((e - delta + h) / sd) - Phi((e - delta - h) / sd)] / (2h) + eps / (2L),
with h = cell / 2 and sd^2 = sigma^2 + extra^2 (extra = an added range uncertainty, e.g. from fitted
sensor positions). delta(r) = a + b log(r / 300 m). The parameters (a, b, sigma, eps) are fitted by maximum
likelihood on TRAINING residuals against the true geometry and environment (fit_noise, CLI below); no
validation or test data.

Localization (box_localize): posterior mean of the source position on a coarse-to-fine grid around a start
point, uniform prior there, product of the per-sensor likelihoods on the present sensors.
CLI: quant_lik.py fit --data <train_data.pkl> (--raw <hermite_distinct> | --fixed-env c,dz) [--out prm.json]
"""
import json, os, sys
import numpy as np
from scipy.special import log_ndtr, ndtr

CELL = 1500.0 / (601 * 0.5)
H = CELL / 2
L_OUT = 50.0
R_REF = 300.0
DEFAULT = {"a": -0.2, "b": -0.25, "sigma": 0.15, "eps": 0.003}


def logp(e, r, prm, extra=0.0):
    """Log likelihood of range errors e = R - r (any broadcastable shapes); r the noise-free range [m]."""
    sd = np.sqrt(prm["sigma"] ** 2 + np.asarray(extra) ** 2)
    d = prm["a"] + prm["b"] * np.log(np.maximum(r, 1.0) / R_REF)
    z1 = (e - d + H) / sd; z2 = (e - d - H) / sd
    # Phi(z1) - Phi(z2), stable in both tails: use the upper tail when both are large
    pin = np.where(z2 > 0, ndtr(-z2) - ndtr(-z1), ndtr(z1) - ndtr(z2))
    return np.log((1 - prm["eps"]) * np.maximum(pin, 0.0) / (2 * H) + prm["eps"] / (2 * L_OUT))


class Table:
    """Fast logp: tabulated in x = e - delta(r) on [-XM, XM] at step DX for a set of sd values (nearest sd used),
    linear interpolation in x; beyond XM the outlier floor. Matches logp to < 1e-3 in log likelihood."""
    XM, DX = 60.0, 0.002

    def __init__(self, prm, extras=(0.0,)):
        self.prm = prm; self.ex = np.asarray(sorted(set(float(v) for v in extras)))
        self.x = np.arange(-self.XM, self.XM + self.DX / 2, self.DX)
        p0 = dict(prm, a=0.0, b=0.0)
        self.T = np.stack([logp(self.x, np.full_like(self.x, R_REF), p0, ex) for ex in self.ex])    # (E, nx)
        self.floor = np.log(prm["eps"] / (2 * L_OUT))

    def lookup(self, e, r, k=0):
        """k (broadcastable to e) indices into self.ex."""
        x = e - (self.prm["a"] + self.prm["b"] * np.log(np.maximum(r, 1.0) / R_REF))
        u = (x + self.XM) / self.DX; i = np.floor(u); f = u - i; i = i.astype(np.int64)
        ok = (i >= 0) & (i < len(self.x) - 1); i = np.clip(i, 0, len(self.x) - 2)
        flat = self.T.reshape(-1); base = np.broadcast_to(k, i.shape) * len(self.x)
        v = flat[base + i] * (1 - f) + flat[base + i + 1] * f
        return np.where(ok, v, self.floor)

    def nearest(self, extra):
        return np.abs(np.asarray(extra)[..., None] - self.ex).argmin(-1)


def fit_noise(E, RR, x0=None):
    from scipy.optimize import minimize
    x0 = x0 or DEFAULT
    th0 = np.array([x0["a"], x0["b"], np.log(x0["sigma"]), np.log(x0["eps"] / (1 - x0["eps"]))])

    def unpack(th):
        return {"a": th[0], "b": th[1], "sigma": float(np.exp(th[2])), "eps": float(1 / (1 + np.exp(-th[3])))}

    def nll(th):
        return -logp(E, RR, unpack(th)).mean()
    r = minimize(nll, th0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 2000})
    return unpack(r.x), float(r.fun)


def _post_mean(C, G, W, R, s, dz, lik, k, prior=None):
    """C (B, K, 2) candidates, G (B, S, 2), W (B, S), R (B, S), s/dz (B,), lik a Table, k (B, S) its sd indices;
    prior optional (mu (B, 2), sd (B,)) Gaussian. -> posterior mean (B, 2), variance (B,)."""
    Dd = np.sqrt(((C[:, :, None, :] - G[:, None]) ** 2).sum(-1) + dz[:, None, None] ** 2)   # (B, K, S)
    r = s[:, None, None] * Dd
    ll = (lik.lookup(R[:, None, :] - r, r, k[:, None, :]) * W[:, None, :]).sum(-1)          # (B, K)
    if prior is not None:
        ll = ll - 0.5 * ((C - prior[0][:, None]) ** 2).sum(-1) / prior[1][:, None] ** 2
    w = np.exp(ll - ll.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    m = (w[..., None] * C).sum(1)
    var = (w * ((C - m[:, None]) ** 2).sum(-1)).sum(1)
    return m, var


def _grid(hw, st):
    o = np.arange(-hw, hw + 1e-9, st); X, Y = np.meshgrid(o, o, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], -1)


PROCS = int(os.environ.get("QL_PROCS", "1"))    # worker processes for the grid posteriors (numpy is single-threaded here)
_W = {}


def _init(lik):
    _W["lik"] = lik


def _run(task):
    fn, args = task
    return fn(*args, _W["lik"])


def pmap(fn, tasks, lik):
    if PROCS <= 1 or len(tasks) < 2:
        return [fn(*t, lik) for t in tasks]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(PROCS, len(tasks)), _init, (lik,)) as p:
        return p.map(_run, [(fn, t) for t in tasks], chunksize=1)


def _loc_chunk(x0, G, W, R, s, dz, k, pr, coarse, fine, lik):
    m, _ = _post_mean(x0[:, None] + _grid(*coarse)[None], G, W, R, s, dz, lik, k, pr)
    return _post_mean(m[:, None] + _grid(*fine)[None], G, W, R, s, dz, lik, k, pr)


def box_localize(G, W, R, s, dz, x0, lik, k=None, prior=None, coarse=(8.0, 0.5), fine=(4.0, 0.2), chunk=256):
    """Posterior mean per point. G (B, S, 2), W (B, S) 0/1, R (B, S) measured peak ranges, s/dz (B,), x0 (B, 2)
    start (least squares); lik a Table; k (B, S) indices of its sd values (added range uncertainty per sensor);
    prior optional Gaussian (mu (B, 2), sd (B,)). Coarse grid +-coarse[0] at coarse[1] around x0, then a fine
    grid +-fine[0] at fine[1] around the coarse mean. Returns (B, 2) estimates and (B,) posterior variance."""
    B, S = R.shape
    k = np.zeros((B, S), np.int64) if k is None else np.broadcast_to(k, (B, S))
    sls = [slice(a, min(a + chunk, B)) for a in range(0, B, chunk)]
    tasks = [(x0[sl], G[sl], W[sl], R[sl], s[sl], dz[sl], np.ascontiguousarray(k[sl]),
              None if prior is None else (prior[0][sl], prior[1][sl]), coarse, fine) for sl in sls]
    res = pmap(_loc_chunk, tasks, lik)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def _env_post(cc, dd, h2, Rc, W, k, lik):   # cc, dd (m, K) candidates
    Dd = np.sqrt(h2[:, None] + np.maximum(dd, 0.0)[:, :, None, None] ** 2)                        # (m, K, n, S)
    r = (1500.0 / cc)[:, :, None, None] * Dd
    ll = (lik.lookup(Rc[:, None] - r, r, k[:, None]) * W[:, None, None, :]).sum((2, 3))
    ll = np.where(dd >= 0, ll, -np.inf)
    w = np.exp(ll - ll.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    mc, md = (w * cc).sum(1), (w * dd).sum(1)
    return mc, md, np.sqrt((w * (cc - mc[:, None]) ** 2).sum(1)), np.sqrt((w * (dd - md[:, None]) ** 2).sum(1))


def _env_cand(cm, dm, spec):
    oc = np.arange(-spec[0][0], spec[0][0] + 1e-9, spec[0][1]); od = np.arange(-spec[1][0], spec[1][0] + 1e-9, spec[1][1])
    OC, OD = np.meshgrid(oc, od, indexing="ij")
    return cm[:, None] + OC.ravel()[None], dm[:, None] + OD.ravel()[None]


def _env_chunk(c0, dz0, h2, Rc, W, k, coarse, fine, lik):
    mc, md, _, _ = _env_post(*_env_cand(c0, dz0, coarse), h2, Rc, W, k, lik)
    return _env_post(*_env_cand(mc, md, fine), h2, Rc, W, k, lik)


def box_env(Pc, Rc, G, W, c0, dz0, lik, k=None, coarse=((12.0, 1.0), (16.0, 2.0)), fine=((2.5, 0.25), (5.0, 0.5)),
            chunk=16):
    """Posterior mean of (c, dz) given known calibration positions Pc (M, n, 2), ranges Rc (M, n, S), sensors
    G (M, S, 2), weights W (M, S), start c0/dz0 (M,) (least squares), uniform prior on the grids (dz >= 0).
    Coarse grid of +-coarse[i][0] at coarse[i][1] around the start (i = c, dz), then fine around the coarse mean.
    k: Table sd indices, (M, S) per sensor or (M, n, S) per range. Returns c, dz (M,) and their posterior sd."""
    M, n, S = Rc.shape
    k = np.zeros((M, n, S), np.int64) if k is None else (np.broadcast_to(k[:, None], (M, n, S)) if np.ndim(k) == 2 else np.broadcast_to(k, (M, n, S)))
    h2 = ((Pc[:, :, None] - G[:, None]) ** 2).sum(-1)                                            # (M, n, S)
    sls = [slice(a, min(a + chunk, M)) for a in range(0, M, chunk)]
    res = pmap(_env_chunk, [(c0[sl], dz0[sl], h2[sl], Rc[sl], W[sl], np.ascontiguousarray(k[sl]), coarse, fine) for sl in sls], lik)
    return tuple(np.concatenate([r[j] for r in res]) for j in range(4))


def load_prm(path):
    return json.load(open(path)) if path else dict(DEFAULT)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "fit":
    import argparse, glob, pickle
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--data", required=True)
    ap.add_argument("--raw", default=None); ap.add_argument("--fixed-env", default=None)
    ap.add_argument("--n-samples", type=int, default=6000); ap.add_argument("--out", default=None)
    A = ap.parse_args()
    envs = {}
    if not A.fixed_env:
        for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
            envs.update(pickle.load(open(f, "rb"))["environments"])
    D = pickle.load(open(A.data, "rb"))
    idx = np.random.default_rng(0).choice(len(D), min(A.n_samples, len(D)), replace=False)
    E, RR = [], []
    for i in idx:
        it = D[i]; sp = np.asarray(it["sensor_pos"])[:, :2]; S = len(sp); g = int(it["geometry_id"])
        c, dz = (map(float, A.fixed_env.split(","))) if A.fixed_env else (envs[g]["c"], envs[g]["h0"] - envs[g]["hr0"])
        y = np.asarray(it["y"])[:, :2]; r = 1500.0 / c * np.sqrt(((y[:, None] - sp[None]) ** 2).sum(-1) + dz ** 2)
        E.append(np.asarray(it["X"], np.float64)[:, S:2 * S] * 1000 - r); RR.append(r)
    E, RR = np.concatenate(E).ravel(), np.concatenate(RR).ravel()
    prm, f = fit_noise(E, RR)
    ll_box = logp(E, RR, {"a": 0.0, "b": 0.0, "sigma": 1e-3, "eps": 1e-3}).mean()
    ll_gauss = (-0.5 * ((E - np.median(E)) / 1.45) ** 2 - np.log(1.45 * np.sqrt(2 * np.pi))).clip(-50).mean()
    print(f"[quant_lik fit] {A.data}: {E.size} ranges; fitted {prm}; mean log lik {-f:.4f} "
          f"(plain box {ll_box:.4f}, Gaussian sd 1.45 clipped {ll_gauss:.4f})", flush=True)
    if A.out:
        json.dump(prm, open(A.out, "w"), indent=1); print("saved", A.out)
