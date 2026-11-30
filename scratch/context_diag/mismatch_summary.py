"""Model-mismatch test summary (24 Nov 2026, notes 13.32; outputs of queue_mismatch.sh).

Per signal (chirp B2, tone B2) and condition (n0 nominal, f1a..f5b): mean MAE over all 50 points (eval seed 0, 10
calibration points) of the learned final models (3 seeds averaged per transit, and the 3-seed ensemble), the gate-
closed ablation, and the classical baselines (chirp: robust LS with the environment fitted, and the LS ranging floor
with the nominal environment; tone: strong-search MFP on 200 deployments and MFP with the nominal true environment);
90% coverage of the learned models (from the evaluation logs); degradation against n0 on identical deployments; paired
learned - classical per deployment (mean difference, 95% deployment-bootstrap interval, Wilcoxon, Holm over all rows).
Usage: mismatch_summary.py [--signals chirp tone]
"""
import argparse, os, re
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
O = os.path.join(REPO, "output/eval_paper/context_diag/mismatch"); LG = os.path.join(HERE, "mismatch_logs")
TAGS = ["n0", "f1a", "f1b", "f2a", "f2b", "f3a", "f3b", "f4a", "f4b", "f5a", "f5b"]
DESC = {"n0": "nominal", "f1a": "theta 0.2", "f1b": "theta 0.4", "f2a": "source 2 m deep", "f2b": "source 5 m deep",
        "f3a": "seabed grade 0.5%", "f3b": "seabed grade 2%", "f4a": "SNR 5 dB", "f4b": "SNR 0 dB",
        "f5a": "depth 120-150 m", "f5b": "sound speed 1540-1560"}
ap = argparse.ArgumentParser(); ap.add_argument("--signals", nargs="+", default=["chirp", "tone"])
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--skip", nargs="*", default=["f4a", "f4b"], help="conditions left out (default: the SNR factor, set aside by the user 25 Nov)")
ap.add_argument("--mfp-alt", nargs="*", default=[], help="tag=name: use mfp_focal_<name>.npz for that condition "
               "(e.g. f5a=f5a_wide: the widened-box MFP, 25 Nov)")
A = ap.parse_args(); rng = np.random.default_rng(0)
ALT = dict(x.split("=") for x in A.mfp_alt)
TAGS = [t for t in TAGS if t not in set(A.skip)]


def by_dep(gids, vals):
    d = defaultdict(list)
    for g, v in zip(gids, vals):
        d[int(g)].append(float(v))
    return {g: np.mean(v) for g, v in d.items()}


def learned(path, model):
    if not os.path.exists(path):
        return None
    Z = np.load(path); k = (Z["model"] == model) & (Z["eval_seed"] == 0)
    if not k.any():
        return None
    t = defaultdict(list)
    for g, tj, v in zip(Z["gid"][k], Z["traj"][k], Z["mae"][k]):
        t[(int(g), int(tj))].append(float(v))   # several training seeds per transit: their mean
    keys = sorted(t)
    return by_dep([g for g, _ in keys], [np.mean(t[kk]) for kk in keys])


def coverage(log, model):
    if not os.path.exists(log):
        return float("nan")
    v = []
    for line in open(log):
        m = re.search(rf"^\s+{model}\s+seed \d+: MAE.*coverage 50/90/95 [\d.]+/([\d.]+)/", line)
        if m:
            v.append(float(m.group(1)))
    return float(np.mean(v)) if v else float("nan")


def classical_chirp(tag):
    p = os.path.join(O, f"b2c_{tag}", "classical.npz")
    if not os.path.exists(p):
        return None
    Z = np.load(p); k = (Z["variant"] == "ls") & (Z["drop"] == 0) & (Z["eval_seed"] == 0)
    return by_dep(Z["gid"][k], Z["mae"][k])


def floor_chirp(tag):
    p = os.path.join(LG, f"floor_b2c_{tag}.log")
    if not os.path.exists(p):
        return float("nan")
    for line in open(p):
        m = re.search(r"ranging floor\)\s+localization MAE\s+([\d.]+)", line)
        if m:
            return float(m.group(1))
    return float("nan")


def mfp(kind, tag):
    p = os.path.join(O, f"mfp_{kind}_{tag}.npz")
    if not os.path.exists(p):
        return None
    Z = np.load(p); return by_dep(Z["gid"], Z["mae"])


def mean_on(d, keys):
    return float(np.mean([d[g] for g in keys])) if d is not None and keys else float("nan")


def paired(a, b):
    keys = sorted(set(a) & set(b))
    if len(keys) < 10:
        return None
    d = np.array([a[g] - b[g] for g in keys])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(A.boot)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), wilcoxon(d).pvalue, np.mean(d < 0), len(keys)


rows = []
for sig in A.signals:
    pre = "b2c" if sig == "chirp" else "b2"
    res = {}
    for tag in TAGS:
        pt = os.path.join(O, f"{pre}_{tag}", "per_transit.npz"); lg = os.path.join(LG, f"eval_{pre}_{tag}.log")
        r = {"new": learned(pt, "new"), "new_ens": learned(pt, "new_ens"), "nogate": learned(pt, "nogate"),
             "cov": coverage(lg, "new")}
        if sig == "chirp":
            r["cls"] = classical_chirp(tag); r["floor"] = floor_chirp(tag); r["cls_true"] = None
        else:
            r["cls"] = mfp("focal", ALT.get(tag, tag)); r["cls_true"] = mfp("true", tag)
        res[tag] = r
    cname = "robust LS (env fitted)" if sig == "chirp" else "MFP strong search (200 dep.)"
    print(f"\n=== {sig} B2: MAE [m], all 50 points, eval seed 0, 10 calibration points; in brackets the change against "
          f"n0 on the same deployments ===")
    print(f"{'condition':24s} {'learned (3 seeds)':>20s} {'ensemble':>16s} {'gate closed':>16s} {'90% cov':>8s} "
          f"{cname:>30s} {'classical, nominal true env':>28s}")
    for tag in TAGS:
        r, r0 = res[tag], res["n0"]
        cells = []
        for key in ("new", "new_ens", "nogate"):
            if r[key] is None:
                cells.append(f"{'-':>16s}"); continue
            ks = sorted(set(r[key]) & set(r0[key] or {}))
            cells.append(f"{mean_on(r[key], sorted(r[key])):6.2f} ({mean_on(r[key], ks) - mean_on(r0[key], ks):+5.2f})"
                         if tag != "n0" and r0[key] else f"{mean_on(r[key], sorted(r[key])):6.2f}        ")
        c = r["cls"]
        if c is None:
            cc = f"{'-':>22s}"
        else:
            ks = sorted(set(c) & set(r0["cls"] or {}))
            cc = (f"{mean_on(c, sorted(c)):6.2f} ({mean_on(c, ks) - mean_on(r0['cls'], ks):+5.2f})" if tag != "n0" and r0["cls"]
                  else f"{mean_on(c, sorted(c)):6.2f}        ")
        if sig == "chirp":
            ct = f"{r['floor']:6.2f}"
        else:
            ct = f"{mean_on(r['cls_true'], sorted(r['cls_true'])):6.2f}" if r["cls_true"] else "-"
        print(f"{tag + ' ' + DESC[tag]:24s} {cells[0]:>20s} {cells[1]:>16s} {cells[2]:>16s} {r['cov']:8.3f} {cc:>30s} {ct:>28s}")
    for tag in TAGS:
        for key in ("new", "new_ens"):
            if res[tag][key] is not None and res[tag]["cls"] is not None:
                p = paired(res[tag][key], res[tag]["cls"])
                if p:
                    rows.append((sig, tag, key, *p))
if rows:
    ps = np.array([r[6] for r in rows]); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j])); adj[j] = run
    print("\n=== paired learned - classical per deployment (negative = learned better); Holm over all rows ===")
    for (sig, tag, key, mu, lo, hi, p, share, n), pa in zip(rows, adj):
        print(f"  {sig:5s} {tag:4s} {DESC[tag]:22s} {key:8s} {mu:+6.2f} m [{lo:+6.2f}, {hi:+6.2f}]  Holm p {pa:.1e}  "
              f"learned better on {share:.0%} of {n} deployments")
