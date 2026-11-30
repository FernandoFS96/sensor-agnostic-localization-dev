"""Why does the learned chirp B2 model beat the classical ranging floor? (24 Nov 2026, notes 13.30, open issue 5)

The learned model gets 1.11-1.19 m on chirp B2 with 10 calibration points; the classical "ranging floor"
(robust trilateration with the TRUE sensor positions and the TRUE environment, peak ranges alone) is 1.37 m.
That floor uses less information than the model: the model also reads the first-arrival range (and the
amplitude and delay-spread features) and is a posterior under the training distribution of source positions.
This check recomputes the floor with more of that information, on the transits of eval_calibration.py
(eval seed 0, cap_traj 6), every point localized independently, true positions and environment throughout:
  peak        peak ranges only, Huber 3 m (the earlier floor)
  both        peak + first-arrival ranges, each standardized by its own bias and scale measured on training
              transits (median and 1.4826 x MAD of the residual against s * slant range), Huber at 1.6 sd
  both_prior  + a Gaussian prior on the source position relative to the array centroid (mean and covariance
              of the training targets), the MAP estimate
Added 24 Nov 2026 (after the feature-shuffle test): systematic range errors the learned model may calibrate.
  *_curve     each range corrected by a bias curve of the MEASURED range (median training residual in 25 m bins,
              its 1.4826 x MAD as the per-bin scale; bins with < 200 records use the global values)
  *_curve_dep + a per-deployment bias: the median residual (after the curve) of the 10 calibration points of the
              donor transit, per range type (known positions there, true geometry as everywhere here)
Evaluation only, CPU. Usage: floor_check_b2c.py [--data-dir <chirp B2 split>] [--raw <hermite_distinct>]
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
ap.add_argument("--train-transits", type=int, default=3000); ap.add_argument("--eval-seed", type=int, default=0)
ap.add_argument("--cap-traj", type=int, default=6); ap.add_argument("--chunk", type=int, default=200)
ap.add_argument("--learned", default="output/eval_paper/context_diag/fin_b2c_n10/per_transit.npz",
                help="per-transit file of the learned finals (same transits) for the side-by-side numbers")
A = ap.parse_args(); t0 = time.time()
envs = {}
for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
    envs.update(pickle.load(open(f, "rb"))["environments"])
sd = lambda g: (1500.0 / envs[int(g)]["c"], envs[int(g)]["h0"] - envs[int(g)]["hr0"])

# ---- residual statistics and the position prior from TRAINING transits (true geometry) ----
tr = pickle.load(open(os.path.join(A.data_dir, "train_data.pkl"), "rb"))
rng = np.random.default_rng(0); pick = rng.choice(len(tr), min(A.train_transits, len(tr)), replace=False)
rp, rf, rel, mp, mf = [], [], [], [], []
for i in pick:
    smp = tr[i]; X = np.asarray(smp["X"], np.float64); y = np.asarray(smp["y"], np.float64)[:, :2]
    G = np.asarray(smp["sensor_pos"], np.float64)[:, :2]; S = G.shape[0]; s, dz = sd(smp["geometry_id"])
    sl = s * np.sqrt(((y[:, None] - G[None]) ** 2).sum(-1) + dz ** 2)
    rp.append((X[:, S:2 * S] * 1000 - sl).ravel()); rf.append((X[:, :S] * 1000 - sl).ravel())
    mp.append((X[:, S:2 * S] * 1000).ravel()); mf.append((X[:, :S] * 1000).ravel())
    rel.append(y - G.mean(0))
del tr
rp, rf, rel, mp, mf = (np.concatenate(v) for v in (rp, rf, rel, mp, mf))
mad = lambda r: 1.4826 * np.median(np.abs(r - np.median(r)))
BP, SP_, BF, SF = np.median(rp), mad(rp), np.median(rf), mad(rf)
MU, COV = rel.mean(0), np.cov(rel.T); ICOV = np.linalg.inv(COV)
EDGES = np.arange(0.0, 2000.0 + 25.0, 25.0)


def bias_curve(meas, res, b0, s0):
    """Median residual and 1.4826 x MAD per 25 m bin of the measured range (global values in sparse bins)."""
    k = np.clip(np.digitize(meas, EDGES) - 1, 0, len(EDGES) - 2); bb = np.full(len(EDGES) - 1, b0); ss = np.full(len(EDGES) - 1, s0)
    for j in range(len(EDGES) - 1):
        r = res[k == j]
        if len(r) >= 200:
            bb[j], ss[j] = np.median(r), max(mad(r), 0.3)
    return bb, ss


CBP, CSP = bias_curve(mp, rp, BP, SP_); CBF, CSF = bias_curve(mf, rf, BF, SF)
lookup = lambda curve, meas: curve[np.clip(np.digitize(meas, EDGES) - 1, 0, len(EDGES) - 2)]
print(f"  bias curves: peak bias over the bins {np.percentile(CBP, 5):+.2f} .. {np.percentile(CBP, 95):+.2f} m (5-95%), "
      f"scale {np.percentile(CSP, 5):.2f} .. {np.percentile(CSP, 95):.2f} m; first arrival bias {np.percentile(CBF, 5):+.2f} .. "
      f"{np.percentile(CBF, 95):+.2f} m, scale {np.percentile(CSF, 5):.2f} .. {np.percentile(CSF, 95):.2f} m", flush=True)
print(f"[floor_check_b2c] training residuals against s x slant range: peak bias {BP:+.2f} m sd {SP_:.2f} m "
      f"(|r| > 20 m {np.mean(np.abs(rp) > 20):.3%}); first arrival bias {BF:+.2f} m sd {SF:.2f} m "
      f"(|r| > 20 m {np.mean(np.abs(rf) > 20):.3%}); source prior mean {MU.round(1)} m, sd "
      f"{np.sqrt(np.diag(COV)).round(1)} m", flush=True)

# ---- held-out transits as in eval_calibration.py ----
by_gid = load_pool(A.data_dir, max(15, A.cap_traj * 3))
pr = pairs(by_gid, A.cap_traj, A.eval_seed)
X = np.stack([tg["X"] for _, tg, _ in pr]).astype(np.float64); Y = np.stack([tg["y"][:, :2] for _, tg, _ in pr]).astype(np.float64)
G = np.stack([tg["sp"][:, :2] for _, tg, _ in pr]).astype(np.float64)
GID = np.array([g for g, _, _ in pr]); TRJ = np.array([tg["traj"] for _, tg, _ in pr])
N, P, S = X.shape[0], X.shape[1], G.shape[1]
s_all = np.array([sd(g)[0] for g in GID]); dz_all = np.array([sd(g)[1] for g in GID])
# per-deployment bias from the donor's first 10 calibration points (after the curve), per range type
Xd = np.stack([dn["X"][:10] for _, _, dn in pr]).astype(np.float64); Yd = np.stack([dn["y"][:10, :2] for _, _, dn in pr]).astype(np.float64)
sld = s_all[:, None, None] * np.sqrt(((Yd[:, :, None] - G[:, None]) ** 2).sum(-1) + dz_all[:, None, None] ** 2)
pkd, fsd = Xd[..., S:2 * S] * 1000, Xd[..., :S] * 1000
DEP_P = np.median((pkd - lookup(CBP, pkd) - sld).reshape(len(pr), -1), 1)
DEP_F = np.median((fsd - lookup(CBF, fsd) - sld).reshape(len(pr), -1), 1)
print(f"  per-deployment bias from 10 calibration points (after the curve): peak sd over transits {DEP_P.std():.2f} m, "
      f"first arrival {DEP_F.std():.2f} m", flush=True)
print(f"  {N} transits, {len(set(GID.tolist()))} deployments (eval seed {A.eval_seed})", flush=True)


def huber(e, d):
    a = np.abs(e); return np.where(a <= d, 0.5 * e ** 2, d * (a - 0.5 * d))


def localize(mode, iters=40):
    err = np.empty((N, P))
    for a in range(0, N, A.chunk):
        sl = slice(a, min(a + A.chunk, N)); m = sl.stop - sl.start
        Gm = np.repeat(G[sl][:, None], P, 1).reshape(m * P, S, 2); cen = Gm.mean(1)
        sm = np.repeat(s_all[sl], P); dzm = np.repeat(dz_all[sl], P)
        pk = X[sl][..., S:2 * S].reshape(m * P, S) * 1000; fs = X[sl][..., :S].reshape(m * P, S) * 1000
        if mode == "peak":   # the earlier floor: raw peak ranges, Huber 3 m
            obs = [(pk, 0.0, 1.0, 3.0)]
        elif mode in ("both", "both_prior"):   # standardized residuals, Huber at 1.6 sd
            obs = [(pk, BP, SP_, 1.6), (fs, BF, SF, 1.6)]
        else:                # bias curves (+ the per-deployment bias)
            dp = np.repeat(DEP_P[sl], P)[:, None] if mode.endswith("_dep") else 0.0
            df_ = np.repeat(DEP_F[sl], P)[:, None] if mode.endswith("_dep") else 0.0
            obs = [(pk, lookup(CBP, pk) + dp, lookup(CSP, pk), 1.6)]
            if mode.startswith("both"):
                obs.append((fs, lookup(CBF, fs) + df_, lookup(CSF, fs), 1.6))
        prior = mode == "both_prior"
        hr = np.sqrt(np.maximum((pk / sm[:, None]) ** 2 - dzm[:, None] ** 2, 1.0)).reshape(m, P, S)
        lin = np.concatenate([trilaterate(G[sl][i], hr[i]) for i in range(m)])
        best, bf = None, None
        for x0 in (lin, cen + MU if prior else cen):
            x = x0.copy(); lam = np.full(len(x), 1e-2)

            def cost(x):
                df = x[:, None] - Gm; Dd = np.sqrt((df ** 2).sum(-1) + dzm[:, None] ** 2) + 1e-9
                es = [(sm[:, None] * Dd - (R - b)) / sc for R, b, sc, _ in obs]
                f = sum(huber(e, d).sum(1) for e, (_, _, _, d) in zip(es, obs))
                if prior:
                    q = x - cen - MU; f = f + 0.5 * np.einsum("mi,ij,mj->m", q, ICOV, q)
                return f, df, Dd, es
            f, df, Dd, es = cost(x)
            for _ in range(iters):
                H = np.zeros((len(x), 2, 2)); g = np.zeros((len(x), 2))
                for e, (_, _, sc, d) in zip(es, obs):
                    J = sm[:, None, None] * df / Dd[..., None] / (sc[..., None] if np.ndim(sc) else sc)
                    w = np.minimum(1.0, d / np.maximum(np.abs(e), 1e-9))
                    H += np.einsum("mk,mki,mkj->mij", w, J, J); g += np.einsum("mk,mki,mk->mi", w, J, e)
                if prior:
                    H += ICOV[None]; g += (x - cen - MU) @ ICOV
                H = H + lam[:, None, None] * (np.trace(H, axis1=1, axis2=2)[:, None, None] / 2 * np.eye(2) + 1e-9 * np.eye(2))
                xn = x - np.linalg.solve(H, g[..., None])[..., 0]
                fn, dfn, Dn, en = cost(xn); b = fn < f
                x = np.where(b[:, None], xn, x); f = np.where(b, fn, f); df = np.where(b[:, None, None], dfn, df)
                Dd = np.where(b[:, None], Dn, Dd); es = [np.where(b[:, None], u, v) for u, v in zip(en, es)]
                lam = np.where(b, lam * 0.3, lam * 10.0).clip(1e-6, 1e6)
            if best is None:
                best, bf = x, f
            else:
                k = f < bf; best = np.where(k[:, None], x, best); bf = np.where(k, f, bf)
        err[sl] = np.linalg.norm(best.reshape(m, P, 2) - Y[sl], axis=-1)
    return err


res = {}
MODES = ("peak", "both", "both_prior", "peak_curve", "both_curve", "peak_curve_dep", "both_curve_dep")
for mode in MODES:
    t1 = time.time(); e = localize(mode); res[mode] = e.mean(1)
    print(f"  {mode:11s} MAE {e.mean():5.3f} m (median point {np.median(e):5.3f}, transit p90 "
          f"{np.percentile(e.mean(1), 90):5.2f})  ({time.time() - t1:.0f} s)", flush=True)
if A.learned and os.path.exists(A.learned):
    Z = np.load(A.learned); key = {(int(g), int(tj)): i for i, (g, tj) in enumerate(zip(GID, TRJ))}
    for mlab in ("new", "new_ens"):
        k = (Z["model"] == mlab) & (Z["eval_seed"] == A.eval_seed)
        if not k.any():
            continue
        pairs_ = [(key[(int(g), int(tj))], v) for g, tj, v in zip(Z["gid"][k], Z["traj"][k], Z["mae"][k]) if (int(g), int(tj)) in key]
        idx = np.array([p[0] for p in pairs_]); lv = np.array([p[1] for p in pairs_])
        if mlab == "new":   # three training seeds: average per transit
            acc = {}
            for i, v in zip(idx, lv):
                acc.setdefault(i, []).append(v)
            idx = np.array(sorted(acc)); lv = np.array([np.mean(acc[i]) for i in idx])
        print(f"  learned {mlab:8s} on the same {len(idx)} transits: MAE {lv.mean():5.3f} m | floors: "
              + ", ".join(f"{m} {res[m][idx].mean():5.3f}" for m in MODES), flush=True)
print(f"[floor_check_b2c] done in {time.time() - t0:.0f} s", flush=True)
