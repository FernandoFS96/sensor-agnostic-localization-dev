"""B3 failure diagnostic, part 2 (26 Nov 2026, user-approved, CPU, evaluation only): what are the learned model's
failed calibrations on B3 (transit MAE > 20 m), and are they the transits whose calibration geometry is poor?

Same transits and donors as the finals (eval seed 0, exact labels, the donor's first n points).
Inputs: the finals' per-transit errors (pfin_b3_n<n>/per_transit.npz: 'new' 5 seeds, 'new_ens'); the classical
least squares with the known environment re-run with its sensor estimates saved (fail_diag/ls_pt.npz, ls_geo.npz;
geo_classical_env.py --save, checked against classical_b3_eiv); the learned geometry stage's estimates on the same
transits (fail_diag/learned_geo.npz, b3_fail_geo.py).
Per transit, from the true layout and the calibration points (B3: one environment, c 1500 m/s, dz 49 m):
  gdop_max   largest per-sensor GDOP of the n calibration points (horizontal Jacobian of the slant range)
  mirror     smallest per-sensor 'mirror margin': RMS change of the n slant ranges when a sensor is reflected across the
             calibration track's best-fit line (range-only calibration from a straight track cannot tell a sensor from
             its mirror image), over the sensors whose mirror image is more than 10 m away
  n_amb      sensors with mirror margin < 2 m and mirror image > 10 m away
  straight   minor / major standard deviation of the calibration points (0 = straight line)
  cal_dist   distance from the calibration points' centroid to the array centroid
  extrap     mean distance from the target transit's points to the nearest calibration point
Deployment-time check (uses only the calibration data and the known environment): resid = largest per-sensor median
|measured peak range - slant range from the estimated sensor| over the calibration points; 'what-if' fallback to least
squares when resid > tau, tau chosen on the val pool, reported on the test pool.
Usage: b3_fail_diag.py [--ns 20,30,40] [--fail 20]
"""
import argparse, os, sys
from collections import Counter
import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
from eval_calibration import load_pool, pairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=os.path.join(REPO, "data/calib_10k/hermite_distinct/processed_delay/geometry_split"))
ap.add_argument("--ns", default="20,30,40"); ap.add_argument("--fail", type=float, default=20.0)
ap.add_argument("--geo-fail", type=float, default=10.0, help="sensor error [m] that counts as a failed sensor estimate")
A = ap.parse_args()
O = os.path.join(REPO, "output/eval_paper/context_diag"); FD = os.path.join(O, "fail_diag")
S_ENV, DZ = 1.0, 49.0
SEEDS = range(5)


def slant(P, G):   # P (N, n, 2) points, G (N, S, 2) sensors -> (N, n, S) slant ranges
    return S_ENV * np.sqrt(((P[:, :, None] - G[:, None]) ** 2).sum(-1) + DZ ** 2)


def auc(score, lab):
    lab = lab.astype(bool)
    if lab.all() or not lab.any():
        return np.nan
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


PR = pairs(load_pool(A.data_dir, 18), 6, 0)
gid = np.array([g for g, _, _ in PR]); traj = np.array([tg["traj"] for _, tg, _ in PR]); pool = np.array([tg["pool"] for _, tg, _ in PR])
Yt = np.stack([tg["y"][:, :2] for _, tg, _ in PR]).astype(np.float64)
Yd = np.stack([dn["y"][:, :2] for _, _, dn in PR]).astype(np.float64)
SPt = np.stack([tg["sp"][:, :2] for _, tg, _ in PR]).astype(np.float64)
N, S = SPt.shape[:2]
Rd = np.stack([dn["X"] for _, _, dn in PR])[..., S:2 * S].astype(np.float64) * 1000
KEY = {(int(g), int(tr)): i for i, (g, tr) in enumerate(zip(gid, traj))}
assert len(KEY) == N
LG = np.load(os.path.join(FD, "learned_geo.npz")); assert (LG["gid"] == gid).all() and (LG["traj"] == traj).all()
LSG = np.load(os.path.join(FD, "ls_geo.npz", ), allow_pickle=True); LSP = np.load(os.path.join(FD, "ls_pt.npz"))
assert (LSG["gid"] == gid).all()


def align(gids, trajs, vals):
    out = np.full(N, np.nan)
    for g, tr, v in zip(gids, trajs, vals):
        out[KEY[(int(g), int(tr))]] = v
    assert not np.isnan(out).any()
    return out


print(f"[b3_fail_diag] {N} transits, {len(set(gid))} deployments (val {np.mean(pool == 'val'):.0%}); failure = transit MAE > {A.fail:g} m; "
      f"failed sensor estimate = error > {A.geo_fail:g} m")
# reference noise of the measured ranges at the true layout (first 30 calibration points)
res_true = np.abs(Rd[:, :30] - slant(Yd[:, :30], SPt))
print(f"  range residual at the TRUE layout (noise level): median {np.median(res_true):.2f} m, p90 {np.percentile(res_true, 90):.2f}, "
      f"per-sensor median, largest sensor: median {np.median(np.median(res_true, 1).max(1)):.2f} m")
FEAT = {}
for n in (int(z) for z in A.ns.split(",")):
    P = Yd[:, :n]
    # ---------------- errors ----------------
    Z = np.load(os.path.join(O, f"pfin_b3_n{n}/per_transit.npz")); k0 = Z["eval_seed"] == 0
    Lm = np.stack([align(Z["gid"][k], Z["traj"][k], Z["mae"][k]) for s in SEEDS
                   for k in [k0 & (Z["model"] == "new") & (Z["train_seed"] == s)]])                       # (5, N)
    k = k0 & (Z["model"] == "new_ens"); Le = align(Z["gid"][k], Z["traj"][k], Z["mae"][k])
    k = (LSP["variant"] == "true_env") & (LSP["n"] == n); Cm = align(LSP["gid"][k], LSP["traj"][k], LSP["mae"][k])
    ref = {20: ("b3_ln0", 20), 30: ("b3_ln0", 30), 40: ("b3_ln0_n40", 40)}[n]
    R0 = np.load(os.path.join(O, "classical_b3_eiv", ref[0] + ".npz")); k = (R0["variant"] == "true_env") & (R0["n"] == ref[1])
    chk = np.abs(align(R0["gid"][k], R0["traj"][k], R0["mae"][k]) - Cm).max()
    LGs = np.stack([LG[f"s{s}_n{n}_G"] for s in SEEDS]).astype(np.float64)                                 # (5, N, S, 2)
    eL = np.linalg.norm(LGs - SPt[None], axis=-1); CG = LSG[f"true_env_n{n}_G"]; eC = np.linalg.norm(CG - SPt, axis=-1)
    fL = Lm > A.fail; fC = Cm > A.fail; fE = Le > A.fail
    print(f"\n==================== n = {n} calibration points ====================")
    print(f"  check: least squares re-run vs classical_b3_eiv, max |diff| {chk:.2e} m; means learned {Lm.mean():.2f} (ens {Le.mean():.2f}), LS {Cm.mean():.2f}")
    print(f"  sensor error median / p90: learned {np.median(eL):.2f} / {np.percentile(eL, 90):.2f} m, LS {np.median(eC):.2f} / {np.percentile(eC, 90):.2f} m")
    # ---------------- 1. how often, and the same transits? ----------------
    rate = fL.mean(1)
    print(f"  [1] failed transits: learned {rate.mean():.1%} (seeds {', '.join(f'{r:.1%}' for r in rate)}), ensemble {fE.mean():.1%}, LS {fC.mean():.1%}")
    both = (fL & fC).mean(1).mean(); lo = (fL & ~fC).mean(1).mean(); co = (~fL & fC).mean(1).mean()
    print(f"      overlap (seed mean): both fail {both:.1%}, only learned {lo:.1%}, only LS {co:.1%}")
    cnt = fL.sum(0); h = Counter(cnt[cnt > 0])
    print(f"      seeds failing on a transit that fails in at least one seed: " + ", ".join(f"{j}: {h[j] / (cnt > 0).sum():.0%}" for j in range(1, 6)))
    dep = {}
    for i, g in enumerate(gid):
        dep.setdefault(g, []).append(i)
    di = list(dep.values())
    dL = np.array([[Lm[s, ix].mean() for ix in di] for s in SEEDS]); dC = np.array([Cm[ix].mean() for ix in di])
    print(f"      deployments with mean > {A.fail:g} m: learned {(dL > A.fail).mean():.1%}, LS {(dC > A.fail).mean():.1%}")
    gap = (Lm - Cm[None]).mean(); ok = ~fL & ~fC[None]
    print(f"      mean gap learned - LS {gap:+.2f} m; on transits where neither fails {((Lm - Cm[None]) * ok).sum() / ok.sum():+.2f} m "
          f"({ok.mean():.1%} of transits, contributing {((Lm - Cm[None]) * ok).sum() / fL.size:+.2f}); from learned-only failures {((Lm - Cm[None]) * (fL & ~fC[None])).sum() / fL.size:+.2f}, "
          f"LS-only failures {((Lm - Cm[None]) * (~fL & fC[None])).sum() / fL.size:+.2f}, both {((Lm - Cm[None]) * (fL & fC[None])).sum() / fL.size:+.2f} m")
    # ---------------- 2. geometry stage or localizer? ----------------
    gL = eL.max(-1) > A.geo_fail; gC = eC.max(-1) > A.geo_fail
    print(f"  [2] learned failures with a failed sensor estimate (> {A.geo_fail:g} m): {(fL & gL).sum() / fL.sum():.0%} "
          f"(failed sensors per such failure: median {np.median((eL > A.geo_fail).sum(-1)[fL & gL]):.0f}); LS failures: {(fC & gC).sum() / max(fC.sum(), 1):.0%}")
    print(f"      transits with a failed sensor estimate: learned {gL.mean():.1%}, LS {gC.mean():.1%}; of those, failed localization: "
          f"learned {(fL & gL).sum() / gL.sum():.0%}, LS {(fC & gC).sum() / max(gC.sum(), 1):.0%}")
    okg = fL & ~gL
    if okg.any():
        print(f"      learned failures with all sensors within {A.geo_fail:g} m: {okg.sum() / fL.sum():.0%}; their max sensor error median "
              f"{np.median(eL.max(-1)[okg]):.1f} m, MAE median {np.median(Lm[okg]):.1f} m")
    # ---------------- 3. mirror images ----------------
    mu = P.mean(1, keepdims=True); C2 = np.einsum("nki,nkj->nij", P - mu, P - mu) / n
    w, V = np.linalg.eigh(C2); nrm = V[:, :, 0]                                                            # minor axis = line normal
    dperp = ((SPt - mu) * nrm[:, None]).sum(-1)                                                            # (N, S) signed
    Mir = SPt - 2 * dperp[..., None] * nrm[:, None]
    r_true = slant(P, SPt); r_mir = slant(P, Mir)
    margin = np.sqrt(((r_mir - r_true) ** 2).mean(1))                                                      # (N, S)
    far = 2 * np.abs(dperp) > A.geo_fail
    dmL = np.linalg.norm(LGs - Mir[None], axis=-1); dmC = np.linalg.norm(CG - Mir, axis=-1)
    bad = eL > A.geo_fail; atm = bad & (dmL < 0.5 * eL)
    print(f"  [3] failed sensor estimates that sit near the sensor's mirror image across the calibration line (closer to mirror than half "
          f"the error): learned {atm.sum() / bad.sum():.0%} of {bad.sum() / 5:.0f} per seed; LS "
          f"{(eC > A.geo_fail)[dmC < 0.5 * eC].sum() / max((eC > A.geo_fail).sum(), 1):.0%} of {(eC > A.geo_fail).sum()}")
    marg_min = np.where(far, margin, np.inf).min(-1); n_amb = (far & (margin < 2.0)).sum(-1)
    # ---------------- 4. features ----------------
    J = (P[:, :, None] - SPt[:, None]) / r_true[..., None] * S_ENV ** 2                                   # d r / d sensor (sign irrelevant)
    JtJ = np.einsum("nksi,nksj->nsij", J, J) + 1e-9 * np.eye(2)
    gdop = np.sqrt(np.trace(np.linalg.inv(JtJ), axis1=-2, axis2=-1)); gdop_max = gdop.max(-1)
    straight = np.sqrt(np.maximum(w[:, 0], 0) / w[:, 1])
    cal_dist = np.linalg.norm(mu[:, 0] - SPt.mean(1), axis=-1)
    extrap = np.sqrt(((Yt[:, :, None] - P[:, None]) ** 2).sum(-1)).min(-1).mean(-1)
    F = dict(gdop_max=gdop_max, mirror=np.where(np.isinf(marg_min), 99.0, marg_min), n_amb=n_amb.astype(float),
             straight=straight, cal_dist=cal_dist, extrap=extrap)
    FEAT[n] = F
    print(f"  [4] feature association; AUC = how well the feature ranks failed above good transits (0.5 = none; < 0.5: low values fail)")
    print(f"      {'feature':10s} {'AUC learned':>11s} {'AUC LS':>7s} {'AUC only-learned':>16s}   failure rate learned / LS by quintile (low -> high)")
    for nm, f in F.items():
        aL = np.mean([auc(f, fL[s]) for s in SEEDS]); aC = auc(f, fC); aO = np.mean([auc(f[~fC], fL[s][~fC]) for s in SEEDS])
        q = np.unique(np.percentile(f, [20, 40, 60, 80])); b = np.digitize(f, q)
        bins = " | ".join(f"{fL[:, b == j].mean():.1%}/{fC[b == j].mean():.1%}" for j in range(len(q) + 1) if (b == j).any())
        print(f"      {nm:10s} {aL:11.2f} {aC:7.2f} {aO:16.2f}   {bins}")
    print(f"      n_amb: transits with >= 1 ambiguous sensor {np.mean(n_amb > 0):.1%}; failure rate there learned {fL[:, n_amb > 0].mean():.1%} / LS "
          f"{fC[n_amb > 0].mean():.1%}; elsewhere {fL[:, n_amb == 0].mean():.1%} / {fC[n_amb == 0].mean():.1%}")
    # ---------------- 5. detectable at deployment time? ----------------
    rL = np.stack([np.median(np.abs(Rd[:, :n] - slant(P, LGs[s])), 1).max(-1) for s in SEEDS])           # (5, N)
    rC = np.median(np.abs(Rd[:, :n] - slant(P, CG)), 1).max(-1)
    print(f"  [5] calibration residual (largest per-sensor median |range residual|): learned median {np.median(rL):.2f} m "
          f"(failed {np.median(rL[fL]):.2f}, good {np.median(rL[~fL]):.2f}); LS median {np.median(rC):.2f} (failed {np.median(rC[fC]):.2f}, good {np.median(rC[~fC]):.2f})")
    print(f"      AUC of the residual for failure: learned {np.mean([auc(rL[s], fL[s]) for s in SEEDS]):.2f}, LS {auc(rC, fC):.2f}")
    va, te = pool == "val", pool == "test"; taus = np.unique(np.percentile(rL[:, va], np.linspace(50, 99.9, 200)))
    hyb = lambda s, tau, msk: np.where(rL[s, msk] > tau, Cm[msk], Lm[s, msk])                             # noqa: E731
    tau = taus[np.argmin([np.mean([hyb(s, tt, va).mean() for s in SEEDS]) for tt in taus])]
    hT = np.array([hyb(s, tau, te) for s in SEEDS]); flag = (rL[:, te] > tau).mean()
    print(f"      what-if fallback to LS when the learned residual > {tau:.2f} m (tau from val): test pool learned {Lm[:, te].mean():.2f}, LS {Cm[te].mean():.2f}, "
          f"fallback {hT.mean():.2f} m (seeds {', '.join(f'{v:.2f}' for v in hT.mean(1))}); {flag:.1%} of transits fall back; "
          f"failed transits {(hT > A.fail).mean():.1%} vs learned {fL[:, te].mean():.1%} / LS {fC[te].mean():.1%}; "
          f"learned better than LS on {np.mean([np.mean(np.array([np.mean(hT[s][gid[te] == g] - Cm[te][gid[te] == g]) for g in np.unique(gid[te])]) < 0) for s in SEEDS]):.0%} of test deployments")
    np.savez_compressed(os.path.join(FD, f"diag_n{n}.npz"), Lm=Lm, Le=Le, Cm=Cm, eL=eL, eC=eC, rL=rL, rC=rC, margin=margin, far=far,
                        gid=gid, traj=traj, pool=pool, **F)
