"""Paired learned-vs-classical comparison on identical transits (21 Nov 2026, notes 13.22 / 13.29).

Learned: per_transit.npz from eval_calibration.py --save-per-transit (a model label with several training seeds
is averaged over them per transit; an ensemble label has one row per transit). Classical: an npz with variant,
eval_seed, gid, traj, mae (classical_drop_b2.py --save-per-transit). Transits are matched on (eval seed,
deployment, transit). The deployment is the independent unit: per deployment, mean over its transits and eval
seeds of (learned - classical); reported: mean difference with a 95% deployment-bootstrap interval, the
Wilcoxon signed-rank p over deployments (Holm-adjusted over all comparisons printed), and the share of
transits where the learned model is closer.
Usage: paired_cmp.py <learned per_transit.npz> <classical.npz> --models new new_ens [--variants ls eiv]
"""
import argparse
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser(); ap.add_argument("learned"); ap.add_argument("classical")
ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--variants", nargs="+", default=["ls", "eiv"])
ap.add_argument("--drop", type=int, default=0); ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--n", type=int, default=None, help="calibration size to select in the classical file (if it holds several)")
A = ap.parse_args(); rng = np.random.default_rng(0)
Zl = np.load(A.learned); Zc = np.load(A.classical)


def per_transit(keys, vals):
    d = defaultdict(list)
    for k, v in zip(keys, vals):
        d[k].append(float(v))
    return {k: np.mean(v) for k, v in d.items()}


rows = []
for m in A.models:
    k = Zl["model"] == m
    L = per_transit(zip(Zl["eval_seed"][k].tolist(), Zl["gid"][k].tolist(), Zl["traj"][k].tolist()), Zl["mae"][k])
    for v in A.variants:
        kc = (Zc["variant"] == v) & (Zc["drop"] == A.drop)
        if A.n is not None and "n" in Zc.files:
            kc &= Zc["n"] == A.n
        C = per_transit(zip(Zc["eval_seed"][kc].tolist(), Zc["gid"][kc].tolist(), Zc["traj"][kc].tolist()), Zc["mae"][kc])
        common = sorted(set(L) & set(C))
        assert len(common) == len(L) == len(C), f"transit sets differ: learned {len(L)}, classical {len(C)}, common {len(common)}"
        dep = defaultdict(list)
        for key in common:
            dep[key[1]].append(L[key] - C[key])
        dd = np.array([np.mean(x) for x in dep.values()])
        b = dd[rng.integers(0, len(dd), (A.boot, len(dd)))].mean(1)
        p = wilcoxon(dd).pvalue
        lm = np.mean([L[x] for x in common]); cm = np.mean([C[x] for x in common])
        win = np.mean([L[x] < C[x] for x in common])
        rows.append([m, v, lm, cm, dd.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), p, win, len(dd), len(common)])
ps = np.array([r[7] for r in rows]); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
for i, j in enumerate(o):   # Holm step-down
    run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
print(f"== {A.learned} vs {A.classical} (drop {A.drop}" + (f", n {A.n}" if A.n is not None else "") + ")")
for r, pa in zip(rows, adj):
    print(f"  {r[0]:9s} vs {r[1]:4s}: learned {r[2]:5.2f}  classical {r[3]:5.2f}  diff {r[4]:+5.2f} [{r[5]:+5.2f}, {r[6]:+5.2f}] m  "
          f"Wilcoxon p {r[7]:.1e} (Holm {pa:.1e})  learned closer on {r[8]:.0%} of transits  ({r[9]} dep., {r[10]} transits)")
