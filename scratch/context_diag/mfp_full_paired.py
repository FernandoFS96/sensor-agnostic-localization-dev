"""Full-set paired test, tone learned finals vs strong-search MFP (26 Nov 2026, user-approved).

Learned: the final suite's per_transit.npz (fin_<bench>_n10, _ln2, _ln5: 10 calibration points of another transit,
all 50 points scored, eval seeds 0-2). MFP: the strong-search fits on 800 deployments (queue_mfp_strong.sh,
mfps_<tag>.npz) re-scored with b2_mfp.py --save-per-transit (scores identical to mfps_mfp_<tag>.log). Both sides use
10 calibration points of another transit of the same deployment, but not the same donor transit or the same GPS-noise
draw, so the pairing is per deployment (the independent unit, as in mismatch_summary.py), not per transit.
Per deployment: learned = mean over eval seeds, transits and (for 'new') the 3 training seeds; MFP = mean over its
6 transits. Reported per row: means on the common deployments, mean difference learned - MFP with a 95% deployment-
bootstrap interval, Wilcoxon signed-rank p (two-sided; Holm over the primary rows), the share of deployments where the
learned model is better, and the median / p90 of the per-deployment errors. Check rows: eval seed 0 only (no Holm).
Usage: mfp_full_paired.py --bench b2|b12
"""
import argparse, os
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
O = os.path.join(REPO, "output/eval_paper/context_diag")
ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True, choices=["b2", "b12", "b1"])
ap.add_argument("--models", nargs="+", default=["new", "new_ens"]); ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--fin-prefix", default="fin", help="learned suite tag prefix (27 Nov 2026: fin320 = the 320k tone finals)")
A = ap.parse_args(); rng = np.random.default_rng(0)
FP = A.fin_prefix
if A.bench == "b1":   # opt-in (27 Nov 2026): B1 theta 0.1, MFP with the true fixed environment and no calibration
    # (b1_mfp.py --only-theta 0.1 --all-points --save-per-transit), so there are no GPS-noise rows; learned side
    # restricted to theta 0.1 below
    CONDS = [("exact env", f"{FP}_b1_n10", "mfp_b1_theta01")]
else:
    MT = {"b2": "b2", "b12": "b1b2"}[A.bench]
    CONDS = [("exact labels", f"{FP}_{A.bench}_n10", f"mfps_{MT}"), ("GPS 2 m", f"{FP}_{A.bench}_n10_ln2", f"mfps_{MT}_ln2"),
             ("GPS 5 m", f"{FP}_{A.bench}_n10_ln5", f"mfps_{MT}_ln5")]


def dep_mean(gids, vals):
    d = defaultdict(list)
    for g, v in zip(gids, vals):
        d[int(g)].append(float(v))
    return {g: np.mean(v) for g, v in d.items()}


def row(Ld, Md):
    common = sorted(set(Ld) & set(Md))
    l = np.array([Ld[g] for g in common]); m = np.array([Md[g] for g in common]); d = l - m
    b = d[rng.integers(0, len(d), (A.boot, len(d)))].mean(1)
    return dict(n=len(common), nl=len(Ld), nm=len(Md), l=l.mean(), m=m.mean(), d=d.mean(), lo=np.percentile(b, 2.5),
                hi=np.percentile(b, 97.5), p=wilcoxon(d).pvalue, win=np.mean(d < 0), lmed=np.median(l), mmed=np.median(m),
                l90=np.percentile(l, 90), m90=np.percentile(m, 90))


prim, chk = [], []
for cname, lt, mt in CONDS:
    Z = np.load(f"{O}/{lt}/per_transit.npz"); M = np.load(f"{O}/mfp_full/{mt}.npz")
    Md = dep_mean(M["gid"], M["mae"])
    for mod in A.models:
        k = Z["model"] == mod
        if A.bench == "b1":
            k &= np.isclose(Z["theta"], 0.1)
        prim.append((cname, mod, row(dep_mean(Z["gid"][k], Z["mae"][k]), Md)))
        k0 = k & (Z["eval_seed"] == 0)
        chk.append((cname, mod, row(dep_mean(Z["gid"][k0], Z["mae"][k0]), Md)))
ps = np.array([r[2]["p"] for r in prim]); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
for i, j in enumerate(o):   # Holm step-down
    run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
if A.bench == "b1":
    print("== tone b1 (theta 0.1): learned finals (10 calibration points) vs MFP with the true environment (no calibration), "
          "per deployment (MAE all 50 points)")
else:
    print(f"== tone {A.bench}: learned finals vs strong-search MFP, per deployment (MAE all 50 points, 10 calibration points)")
for (c, mod, r), pa in zip(prim, adj):
    print(f"  {c:12s} {mod:8s} learned {r['l']:5.2f}  MFP {r['m']:5.2f}  diff {r['d']:+5.2f} [{r['lo']:+5.2f}, {r['hi']:+5.2f}] m  "
          f"Wilcoxon p {r['p']:.1e} (Holm {pa:.1e})  learned better on {r['win']:.0%} of deployments  "
          f"median {r['lmed']:.2f} / {r['mmed']:.2f}  p90 {r['l90']:.2f} / {r['m90']:.2f}  ({r['n']} dep.; learned {r['nl']}, MFP {r['nm']})")
print("  check, eval seed 0 only:")
for c, mod, r in chk:
    print(f"  {c:12s} {mod:8s} learned {r['l']:5.2f}  MFP {r['m']:5.2f}  diff {r['d']:+5.2f} [{r['lo']:+5.2f}, {r['hi']:+5.2f}]  "
          f"learned better on {r['win']:.0%}  ({r['n']} dep.)")
