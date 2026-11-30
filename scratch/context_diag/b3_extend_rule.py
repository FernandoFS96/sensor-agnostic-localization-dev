"""Straight calibration tracks, a fully learned remedy at deployment time (26 Nov 2026, user request, CPU, evaluation
only): flag the calibration with the geometry stage's own predicted uncertainty and extend it, instead of falling back
to least squares.

Base protocol: the donor's first 30 points (the finals, eval seed 0, exact labels). Rules:
  fixed n          every transit uses the first n points (30 / 40 / 50)
  learned flag     learned model; if the largest predicted sensor sd at 30 points exceeds --sd-thr (fixed, not tuned),
                   the calibration continues to 50 points (the same donor transit, its first 50 points)
  LS flag          least squares' own real-practice check: the GDOP of its fitted layout (largest sensor; the covariance
                   of the fit up to the range noise), the same share of transits continue to 50 points
  straight rule    model-free operator rule, for both methods: the same share of transits, the straightest calibration
                   tracks (minor / major sd of the first 30 points), continue to 50 points
Per rule: mean error, failed transits (> 20 m), mean calibration points used, and the paired learned - LS difference per
deployment (95% bootstrap interval).
Usage: b3_extend_rule.py --bench b3|b3e
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
from eval_calibration import load_pool, pairs  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True, choices=["b3", "b3e"])
ap.add_argument("--sd-thr", type=float, default=10.0); ap.add_argument("--ext", type=int, default=50)
# opt-in (28 Nov 2026, two-candidate seeds): another learned suite / model label / geometry file
ap.add_argument("--lt", default=None, help="per-transit tag pattern, e.g. mfin_b3_n{} (default pfin_<bench>_n{})")
ap.add_argument("--model", default="new", help="model label in those files (default new)")
ap.add_argument("--geo", default=None, help="b3_fail_geo.py output, relative to context_diag (default the finals')")
A = ap.parse_args()
O = os.path.join(REPO, "output/eval_paper/context_diag"); C = os.path.join(O, "classical_b3_eiv")
if A.bench == "b3":
    DD = "data/calib_10k/hermite_distinct/processed_delay/geometry_split"; LT = "pfin_b3_n{}"; GEO = "fail_diag/learned_geo.npz"
    CL = {30: ("b3_ln0", "true_env"), 40: ("b3_ln0_n40", "true_env"), 50: ("b3_ln0_n50", "true_env")}
    LSG = np.load(os.path.join(O, "fail_diag/ls_geo.npz"), allow_pickle=True); LSG30, DZ30 = LSG["true_env_n30_G"], 49.0
else:
    DD = "data/calib_env/hermite_distinct/processed_delay/geometry_split"; LT = "pfin_b3e_n{}"; GEO = "fail_diag/learned_geo_b3e.npz"
    CL = {30: ("b3e_ln0", "full"), 40: ("b3e_ln0_n40", "full"), 50: ("b3e_ln0_n50", "full")}
    LSG = None
    if os.path.exists(os.path.join(O, "fail_diag/ls_geo_b3e.npz")):
        LSG = np.load(os.path.join(O, "fail_diag/ls_geo_b3e.npz"), allow_pickle=True); LSG30, DZ30 = LSG["full_n30_G"], LSG["full_n30_dz"][:, None, None]
LT = A.lt or LT; GEO = A.geo or GEO
PR = pairs(load_pool(os.path.join(REPO, DD), 18), 6, 0)
gid = np.array([g for g, _, _ in PR]); traj = np.array([tg["traj"] for _, tg, _ in PR]); N = len(PR)
KEY = {(int(g), int(t)): i for i, (g, t) in enumerate(zip(gid, traj))}
P30 = np.stack([dn["y"][:30, :2] for _, _, dn in PR]).astype(np.float64)
w = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", P30 - P30.mean(1, keepdims=True), P30 - P30.mean(1, keepdims=True)))
straight = np.sqrt(np.maximum(w[:, 0], 0) / w[:, 1])
G = np.load(os.path.join(O, GEO)); assert (G["gid"] == gid).all() and (G["traj"] == traj).all()
if LSG is not None:
  assert (LSG["gid"] == gid).all()
  Rh = P30[:, :, None] - LSG30[:, None]; J = Rh / np.sqrt((Rh ** 2).sum(-1, keepdims=True) + DZ30[..., None] ** 2 if np.ndim(DZ30) else (Rh ** 2).sum(-1, keepdims=True) + DZ30 ** 2)
  gdop_ls = np.sqrt(np.trace(np.linalg.inv(np.einsum("nksi,nksj->nsij", J, J) + 1e-9 * np.eye(2)), axis1=-2, axis2=-1)).max(-1)
sdmax = np.stack([np.linalg.norm(G[f"s{s}_n30_sd"], axis=-1).max(-1) for s in range(5)])               # (5, N)


def align(g, t, v):
    out = np.full(N, np.nan)
    for a, b, c in zip(g, t, v):
        out[KEY[(int(a), int(b))]] = c
    assert not np.isnan(out).any(); return out


L, Cm = {}, {}
for n in (30, 40, 50):
    Z = np.load(os.path.join(O, LT.format(n), "per_transit.npz")); k0 = (Z["eval_seed"] == 0) & (Z["model"] == A.model)
    L[n] = np.stack([align(Z["gid"][k], Z["traj"][k], Z["mae"][k]) for s in range(5) for k in [k0 & (Z["train_seed"] == s)]])
    f, var = CL[n]; Zc = np.load(os.path.join(C, f + ".npz")); k = (Zc["variant"] == var) & (Zc["n"] == n)
    Cm[n] = align(Zc["gid"][k], Zc["traj"][k], Zc["mae"][k])
deps = [np.flatnonzero(gid == g) for g in np.unique(gid)]
rng = np.random.default_rng(0)


def paired(l, c):   # l (5, N) or (N,), c (N,): per-deployment learned - LS, bootstrap over deployments
    l = np.atleast_2d(l).mean(0); d = np.array([l[ix].mean() - c[ix].mean() for ix in deps])
    b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return f"{d.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}], learned better on {np.mean(d < 0):.0%} of deployments"


def show(name, l, c, pts_l, pts_c):
    print(f"  {name:34s} learned {np.mean(l):6.2f} (failed {np.mean(l > 20):5.2%}, {np.mean(pts_l):4.1f} pts)   LS {c.mean():6.2f} "
          f"(failed {np.mean(c > 20):5.2%}, {np.mean(pts_c):4.1f} pts)   paired {paired(l, c)}")


print(f"=== {A.bench}: base 30 calibration points, extension to {A.ext}; learned flag = largest predicted sensor sd > {A.sd_thr:g} m")
for n in (30, 40, 50):
    show(f"fixed n = {n}", L[n], Cm[n], [n], [n])
flag = sdmax > A.sd_thr; share = flag.mean()
print(f"  learned flag raised on {share:.1%} of transits (seeds {', '.join(f'{v:.1%}' for v in flag.mean(1))}); "
      f"failed transits at 30 points caught by it: {np.mean(flag[L[30] > 20]):.0%}; flagged transits that had not failed: {np.mean(L[30][flag] <= 20):.0%}")
Lf = np.where(flag, L[A.ext], L[30]); pts = np.where(flag, A.ext, 30)
st = straight < np.percentile(straight, 100 * share)
Ls = np.where(st[None], L[A.ext], L[30]); Cs = np.where(st, Cm[A.ext], Cm[30]); ptss = np.where(st, A.ext, 30)
show("learned flag / LS straight rule", Lf, Cs, pts, ptss)
show("straight rule for both", Ls, Cs, ptss, ptss)
if LSG is not None:
  lf = gdop_ls > np.percentile(gdop_ls, 100 * (1 - share)); Cg = np.where(lf, Cm[A.ext], Cm[30])
  show("learned flag / LS covariance flag", Lf, Cg, pts, np.where(lf, A.ext, 30))
  print(f"  LS covariance flag catches {np.mean(lf[Cm[30] > 20]):.0%} of the LS failures at 30 points (straight rule {np.mean(st[Cm[30] > 20]):.0%})")
print(f"  learned, flagged transits only: at 30 points {L[30][flag].mean():.2f}, after extension {L[A.ext][flag].mean():.2f}; "
      f"still failed after extension {np.mean(L[A.ext][flag] > 20):.1%} of flagged")
