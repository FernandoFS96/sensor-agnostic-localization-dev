"""Chirp B2 floor with both quantized ranges (30 Nov 2026, notes Current state "Pending": the 320k chirp model, 0.81 m,
is below the single-range box floor, 1.18-1.20 m). DIAGNOSTIC, not a baseline (baseline realism rule: the classical
baselines stay robust LS / EIV).

Both range features are tap indices on the same 4.99 m grid: the peak range and the first arrival (the first tap above
a fraction of the record peak, data/process_data.py). So k = (first arrival - peak) / cell is an integer, and which k
occurs depends on where the true arrival falls inside the cell (the pulse's leading edge crosses the threshold one tap
earlier or later). Jointly the two ranges can resolve the range below one cell; the peak alone cannot. Here every
point is localized on its own with the TRUE sensor positions and environment, under an empirical likelihood measured
on training transits (true geometry):
  box_peak     the soft box likelihood on the peak range (floor_check_uniform.py's box_mean; the earlier floor)
  emp_peak     the empirical peak-residual density p(r_peak) (0.1 m bins, light smoothing)
  emp_joint    the empirical joint p(r_peak, k), k = round((first arrival - peak) / cell)
  emp_joint_pr + the empirical source-position prior (training targets relative to the sensor centroid, 5 m bins)
Posterior mean on a 0.2 m grid of +-W m around the robust least-squares estimate (peak ranges); also the MAP for
emp_joint. Same transits as floor_check_uniform.py (eval seed 0, cap_traj 6, the same random subset), and the learned
models' per-transit errors on those transits for comparison.
Evaluation only, CPU. Usage: floor_check_joint.py [--max-transits 800] [--learned <per_transit.npz> ...]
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
ap.add_argument("--max-transits", type=int, default=800); ap.add_argument("--eval-seed", type=int, default=0)
ap.add_argument("--cap-traj", type=int, default=6); ap.add_argument("--window", type=float, default=8.0)
ap.add_argument("--res", type=float, default=0.2); ap.add_argument("--slack", type=float, default=0.3)
ap.add_argument("--tau", type=float, default=0.3); ap.add_argument("--cell", type=float, default=1500.0 / (601 * 0.5))
ap.add_argument("--train-transits", type=int, default=3000); ap.add_argument("--bin", type=float, default=0.1)
ap.add_argument("--learned", nargs="*", default=["160k=output/eval_paper/context_diag/fin_b2c_n10/per_transit.npz",
                                                 "320k=output/eval_paper/context_diag/fin320_b2c_n10/per_transit.npz"])
A = ap.parse_args(); t0 = time.time()
envs = {}
for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
    envs.update(pickle.load(open(f, "rb"))["environments"])
sdz = lambda g: (1500.0 / envs[int(g)]["c"], envs[int(g)]["h0"] - envs[int(g)]["hr0"])
CELL, H = A.cell, A.cell / 2

# ---- empirical likelihood and prior from TRAINING transits (true geometry) ----
tr = pickle.load(open(os.path.join(A.data_dir, "train_data.pkl"), "rb"))
rng = np.random.default_rng(0); pick = rng.choice(len(tr), min(A.train_transits, len(tr)), replace=False)
RP, KK, REL = [], [], []
for i in pick:
    smp = tr[i]; X = np.asarray(smp["X"], np.float64); y = np.asarray(smp["y"], np.float64)[:, :2]
    G = np.asarray(smp["sensor_pos"], np.float64)[:, :2]; S = G.shape[0]; s, dz = sdz(smp["geometry_id"])
    sl = s * np.sqrt(((y[:, None] - G[None]) ** 2).sum(-1) + dz ** 2)
    pk, fa = X[:, S:2 * S] * 1000, X[:, :S] * 1000
    RP.append((pk - sl).ravel()); KK.append(((fa - pk) / CELL).ravel()); REL.append(y - G.mean(0))
del tr
RP, KK, REL = np.concatenate(RP), np.concatenate(KK), np.concatenate(REL)
kfrac = np.abs(KK - np.round(KK)); KK = np.round(KK).astype(int)
kv, kc = np.unique(KK, return_counts=True); big = kc / len(KK) >= 0.001
print(f"[floor_check_joint] {len(RP)} training records: |k - round(k)| max {kfrac.max():.2e} (k integer = same grid); "
      f"k shares " + ", ".join(f"{v:+d}: {100 * c / len(KK):.1f}%" for v, c in zip(kv[big], kc[big]))
      + f"; other k (first arrival in the noise, far before the peak) {100 * kc[~big].sum() / len(KK):.2f}%", flush=True)
KMIN, KMAX = -6, 1
KK = KK.clip(KMIN, KMAX)
EDG = np.arange(-12.0, 12.0 + 1e-9, A.bin); NB = len(EDG) - 1


def smooth(h, w=2):
    """Gaussian smoothing along the residual axis (sd w bins)."""
    k = np.exp(-0.5 * (np.arange(-3 * w, 3 * w + 1) / w) ** 2); k /= k.sum()
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), -1, h)


hp = smooth(np.histogram(RP, EDG)[0].astype(float) + 0.0)
LP = np.log(hp / hp.sum() / A.bin + 1e-9)                                     # log p(r_peak), (NB,)
hj = np.stack([np.histogram(RP[KK == k], EDG)[0] for k in range(KMIN, KMAX + 1)]).astype(float)
hj = smooth(hj)
LJ = np.log(hj / hj.sum() / A.bin + 1e-9)                                     # log p(r_peak, k), (NK, NB)
for k in range(KMIN, KMAX + 1):
    m = KK == k
    if m.mean() > 0.005:
        print(f"  k {k:+d}: {100 * m.mean():5.1f}% of records, r_peak mean {RP[m].mean():+.2f} sd {RP[m].std():.2f} m", flush=True)
PE = np.arange(-1200.0, 1200.0 + 1e-9, 5.0)
hpr = np.histogram2d(REL[:, 0], REL[:, 1], [PE, PE])[0] + 0.5
LPR = np.log(hpr / hpr.sum())


def ls_localize(Gt, s, dz, Rm, iters=40, d=3.0):
    """Robust LS (Huber 3 m) of the points of one transit: Rm (P, S) peak ranges (floor_check_uniform.py)."""
    hr = np.sqrt(np.maximum((Rm / s) ** 2 - dz ** 2, 1.0)); x = trilaterate(Gt, hr); lam = np.full(len(x), 1e-2)
    def cost(x):
        df = x[:, None] - Gt[None]; Dd = np.sqrt((df ** 2).sum(-1) + dz ** 2) + 1e-9; e = s * Dd - Rm
        a = np.abs(e); return np.where(a <= d, 0.5 * e ** 2, d * (a - 0.5 * d)).sum(1), df, Dd, e
    f, df, Dd, e = cost(x)
    for _ in range(iters):
        J = s * df / Dd[..., None]; w = np.minimum(1.0, d / np.maximum(np.abs(e), 1e-9))
        Hh = np.einsum("pk,pki,pkj->pij", w, J, J); g = np.einsum("pk,pki,pk->pi", w, J, e)
        Hh = Hh + lam[:, None, None] * (np.trace(Hh, axis1=1, axis2=2)[:, None, None] / 2 * np.eye(2) + 1e-6 * np.eye(2))
        xn = x - np.linalg.solve(Hh, g[..., None])[..., 0]; fn, dfn, Dn, en = cost(xn); b = fn < f
        x = np.where(b[:, None], xn, x); f = np.where(b, fn, f); df = np.where(b[:, None, None], dfn, df)
        Dd = np.where(b[:, None], Dn, Dd); e = np.where(b[:, None], en, e); lam = np.where(b, lam * 0.3, lam * 10).clip(1e-6, 1e6)
    return x


# ---- the evaluation transits (as floor_check_uniform.py) ----
by_gid = load_pool(A.data_dir, max(15, A.cap_traj * 3))
pr = pairs(by_gid, A.cap_traj, A.eval_seed)
rng = np.random.default_rng(0); sel = np.sort(rng.choice(len(pr), min(A.max_transits, len(pr)), replace=False))
pr = [pr[i] for i in sel]
X = np.stack([tg["X"] for _, tg, _ in pr]).astype(np.float64); Y = np.stack([tg["y"][:, :2] for _, tg, _ in pr]).astype(np.float64)
G = np.stack([tg["sp"][:, :2] for _, tg, _ in pr]).astype(np.float64)
GID = np.array([g for g, _, _ in pr]); TRJ = np.array([tg["traj"] for _, tg, _ in pr])
N, P, S = X.shape[0], X.shape[1], G.shape[1]
print(f"[floor_check_joint] {N} evaluation transits ({len(set(GID.tolist()))} deployments), grid +-{A.window} m at {A.res} m",
      flush=True)
off = np.arange(-A.window, A.window + 1e-9, A.res); OX, OY = np.meshgrid(off, off, indexing="ij")
OFF = np.stack([OX.ravel(), OY.ravel()], -1)
VAR = ("ls", "box_peak", "emp_peak", "emp_joint", "emp_joint_map", "emp_joint_pr")
err = {k: np.empty((N, P)) for k in VAR}
for i in range(N):
    Rm = X[i][:, S:2 * S] * 1000; Fm = X[i][:, :S] * 1000; s, dz = sdz(GID[i])
    kobs = np.round((Fm - Rm) / CELL).astype(int).clip(KMIN, KMAX) - KMIN     # (P, S)
    x0 = ls_localize(G[i], s, dz, Rm)
    C = x0[:, None, :] + OFF[None]                                             # (P, K, 2)
    pred = s * np.sqrt(((C[:, :, None, :] - G[i][None, None]) ** 2).sum(-1) + dz ** 2)   # (P, K, S)
    r = Rm[:, None, :] - pred                                                  # r_peak at each candidate
    lbox = -np.logaddexp(0.0, -(H + A.slack - np.abs(r)) / A.tau).sum(-1)
    b = np.floor((r - EDG[0]) / A.bin).astype(int); ok = (b >= 0) & (b < NB); bc = b.clip(0, NB - 1)
    lemp = np.where(ok, LP[bc], -30.0).sum(-1)
    ljoint = np.where(ok, LJ[np.broadcast_to(kobs[:, None, :], bc.shape), bc], -30.0).sum(-1)
    rel = C - G[i].mean(0); pi = np.floor((rel - PE[0]) / 5.0).astype(int).clip(0, len(PE) - 2)
    lprior = LPR[pi[..., 0], pi[..., 1]]
    est = {"ls": x0}
    for k, ll in (("box_peak", lbox), ("emp_peak", lemp), ("emp_joint", ljoint), ("emp_joint_pr", ljoint + lprior)):
        w = np.exp(ll - ll.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); est[k] = (w[..., None] * C).sum(1)
    est["emp_joint_map"] = C[np.arange(P), ljoint.argmax(1)]
    for k in VAR:
        err[k][i] = np.linalg.norm(est[k] - Y[i], axis=-1)
    if i % 200 == 0:
        print(f"  {i + 1}/{N} transits, {time.time() - t0:.0f} s", flush=True)
print("Floors (true positions and environment, every point on its own), MAE over all 50 points:", flush=True)
for k in VAR:
    e = err[k]
    print(f"  {k:14s} MAE {e.mean():5.3f} m (median point {np.median(e):5.3f}, transit p90 {np.percentile(e.mean(1), 90):5.2f})", flush=True)
key = {(int(g), int(tj)): i for i, (g, tj) in enumerate(zip(GID, TRJ))}
for spec in A.learned:
    tag, f = spec.split("=", 1)
    if not os.path.exists(f):
        continue
    Z = np.load(f)
    for mlab in ("new", "new_ens"):
        k = (Z["model"] == mlab) & (Z["eval_seed"] == A.eval_seed)
        acc = {}
        for g, tj, v in zip(Z["gid"][k], Z["traj"][k], Z["mae"][k]):
            if (int(g), int(tj)) in key:
                acc.setdefault(key[(int(g), int(tj))], []).append(v)
        idx = np.array(sorted(acc)); lv = np.array([np.mean(acc[j]) for j in idx])
        print(f"  learned {tag} {mlab:8s} on the same {len(idx)} transits: MAE {lv.mean():5.3f} m | "
              + ", ".join(f"{v} {err[v].mean(1)[idx].mean():5.3f}" for v in VAR), flush=True)
print(f"[floor_check_joint] done in {time.time() - t0:.0f} s", flush=True)
