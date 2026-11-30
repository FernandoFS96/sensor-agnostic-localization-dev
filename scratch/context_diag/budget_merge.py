"""Tone finals, each learned model at its better validated budget (28 Nov 2026, user decision).

The 320k schedule helps the context model (B2 validation 1.28 vs 1.54 m) but the gate-closed ablation's training breaks down
in the long high-learning-rate phase (4.2 vs 3.8 m), so every model (context model 'new', gate-closed ablation 'nogate',
true-environment bound 'bound') is taken at the budget with the lower mean best validation MAE over its seeds (read from
the runs' train_log.csv). Merged tables: each model's rows come from the suite of its chosen budget (fin_<bench>_* = 160k,
fin320_<bench>_* = 320k). Both suites use the same evaluation script, eval seeds and donor transits; checked here on the
reference models scored in both (C80 / pfn80 / small80: identical errors expected).
Per condition: mean MAE per model (ensemble '_ens' too) at the chosen budget, the other budget in brackets, and where both
the context model and the ablation have per-transit files, the paired context - ablation difference per deployment
(mean over transits, train and eval seeds; 95% deployment bootstrap). on_b1: theta 0.1 only (as split_check.py --theta 0.1).
The gap-to-bound claim is made at the matched 160k budget (user decision 28 Nov: the 320k ablation and bound did not train
stably), so the context - bound comparison is printed for the 160k suite only ('controlled, all at 160k': gap closed =
(ablation - context) / (ablation - bound)); the merged rows pair the 320k context model with the 160k ablation.
Usage: budget_merge.py --bench b2|b12|b2c [--p160 fin --p320 fin320]
"""
import argparse, csv, glob, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
O = os.path.join(REPO, "output/eval_paper/context_diag")
ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True, choices=["b2", "b12", "b2c"])
ap.add_argument("--p160", default="fin"); ap.add_argument("--p320", default="fin320"); ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--choice-only", action="store_true", help="print the budget choice per model (CHOICE <model> <budget>) and stop")
A = ap.parse_args(); rng = np.random.default_rng(0)
PRE = {"b2": "PD_B", "b12": "B12", "b2c": "PD_B"}[A.bench]; SUF = "_chirp" if A.bench == "b2c" else ""
FAM = {"new": ("lean", 3), "nogate": ("nogate", 3), "bound": ("bound", 2)}
if A.bench == "b2c":   # chirp B2 (29 Nov 2026): context model + ablation only, no bound in the chirp finals
    del FAM["bound"]
BUD = {"160k": A.p160, "320k": A.p320}


def best_val(name, n):
    v = []
    for s in range(n):
        d = sorted(glob.glob(os.path.join(REPO, f"output/hydra/training/*/{name}/seed_{s}")))
        f = d[-1] + "/train_log.csv" if d else None
        if f is None or not os.path.exists(f):
            continue
        T = np.genfromtxt(f, delimiter=",", names=True)
        with open(d[-1] + "/config.yaml") as fh:   # finished runs only: last logged epoch = training.epochs
            ep = next(int(l.split(":")[1]) for l in fh if l.startswith("  epochs:"))
        if int(T["epoch"][-1]) != ep:
            continue
        v.append(np.nanmin(T["val_mae"]))
    return v


print(f"== {A.bench}: budget per model by mean best validation MAE over seeds")
CH = {}
for fam, (key, n) in FAM.items():
    vals = {b: best_val(f"{PRE}_{key}_win_d192_l6_f2{SUF}_r{b}_ln5", n) for b in BUD}
    ok = {b: v for b, v in vals.items() if len(v) == n}
    CH[fam] = min(ok, key=lambda b: np.mean(ok[b])) if ok else None
    desc = "   ".join(f"{b}: {' / '.join(f'{x:.3f}' for x in v)}" + (f" (mean {np.mean(v):.3f})" if v else " (none)")
                       + ("" if len(v) == n else f" [{len(v)}/{n} seeds, not eligible]") for b, v in vals.items())
    print(f"  {fam:7s} -> {CH[fam]}   {desc}")

if A.choice_only:   # a choice only once every seed of BOTH budgets has finished ("none" otherwise)
    for fam, (key, n) in FAM.items():
        done = all(len(best_val(f"{PRE}_{key}_win_d192_l6_f2{SUF}_r{b}_ln5", n)) == n for b in BUD)
        print(f"CHOICE {fam} {CH[fam] if done else 'none'}")
    raise SystemExit(0)


def read_csv(tag):
    f = os.path.join(O, tag, "results.csv")
    if not os.path.exists(f):
        return None
    with open(f) as fh:
        return {r["model"]: float(r["mean"]) for r in csv.DictReader(fh) if r["metric"] == "overall"}


def read_pt(tag, theta):
    f = os.path.join(O, tag, "per_transit.npz")
    if not os.path.exists(f):
        return None
    Z = dict(np.load(f))
    if theta is not None:
        k = np.isclose(Z["theta"], theta); Z = {a: (b[k] if np.ndim(b) else b) for a, b in Z.items()}
    return Z


def dep_mean(Z, mod):
    k = Z["model"] == mod; d = defaultdict(list)
    for g, v in zip(Z["gid"][k], Z["mae"][k]):
        d[int(g)].append(float(v))
    return {g: np.mean(v) for g, v in d.items()}


def paired(Za, ma, Zb, mb):
    a, b = dep_mean(Za, ma), dep_mean(Zb, mb); common = sorted(set(a) & set(b))
    if not common:
        return None
    d = np.array([a[g] - b[g] for g in common]); bs = d[rng.integers(0, len(d), (A.boot, len(d)))].mean(1)
    return f"{d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] m, context better on {np.mean(d < 0):.0%} of {len(d)} deployments"


def pt_ref_check(Z1, Z2, refs):
    out = []
    for m in refs:
        def key(Z):
            k = Z["model"] == m
            o = np.lexsort((Z["traj"][k], Z["gid"][k], Z["eval_seed"][k], Z["train_seed"][k]))
            return Z["mae"][k][o]
        x, y = key(Z1), key(Z2)
        out.append(f"{m} {'n/a' if len(x) != len(y) else f'max |diff| {np.abs(x - y).max():.1e}'}")
    return ", ".join(out)


tags = sorted({os.path.basename(p)[len(A.p320) + 1 + len(A.bench) + 1:] for p in glob.glob(os.path.join(O, f"{A.p320}_{A.bench}_*"))
               if os.path.isdir(p) and not p.endswith("controls")})
for c in tags:
    t160, t320 = f"{A.p160}_{A.bench}_{c}", f"{A.p320}_{A.bench}_{c}"
    th = 0.1 if c.startswith("on_b1") else None
    P = {"160k": read_pt(t160, th), "320k": read_pt(t320, th)}
    R = {"160k": read_csv(t160), "320k": read_csv(t320)}
    if R["160k"] is None or R["320k"] is None:
        print(f"\n-- {c}: missing {'160k' if R['160k'] is None else '320k'} suite"); continue
    usept = P["160k"] is not None and P["320k"] is not None
    if usept:
        M = {b: {m: float(Z["mae"][Z["model"] == m].mean()) for m in np.unique(Z["model"])} for b, Z in P.items()}
    else:
        M = R
    fams = [f"{f}{s}" for f in FAM for s in ("", "_ens")]
    refs = sorted(m for m in set(M["160k"]) & set(M["320k"]) if m.split("_")[0] not in FAM and not m.endswith("_ensm"))
    print(f"\n-- {c}{' (theta 0.1)' if th else ''}")
    for m in fams:
        b = CH[m.split("_")[0]]
        if b is None or m not in M[b]:
            continue
        o = "320k" if b == "160k" else "160k"
        print(f"  {m:11s} {M[b][m]:6.2f}  ({b}; {o}: {M[o][m]:.2f})" if m in M[o] else f"  {m:11s} {M[b][m]:6.2f}  ({b})")
    if refs:
        chk = pt_ref_check(P["160k"], P["320k"], refs) if usept else ", ".join(
            f"{m} {M['160k'][m]:.4f} / {M['320k'][m]:.4f}" for m in refs)
        print(f"  reference check (160k / 320k suites): {chk}")
    Z = P["160k"]   # controlled comparison at the matched 160k budget (user decision 28 Nov: the gap-to-bound claim is made here)
    if Z is not None and {"new", "nogate", "bound"} <= set(Z["model"]):
        mn = {m: float(Z["mae"][Z["model"] == m].mean()) for m in ("new", "nogate", "bound")}
        print(f"  controlled, all at 160k: context {mn['new']:.2f}, ablation {mn['nogate']:.2f}, bound {mn['bound']:.2f}; "
              f"gap closed {(mn['nogate'] - mn['new']) / (mn['nogate'] - mn['bound']):.0%}; "
              f"paired context - bound {paired(Z, 'new', Z, 'bound')}")
    for a, b_ in (("new", "nogate"), ("new_ens", "nogate_ens")):
        ba, bb = CH[a.split("_")[0]], CH[b_.split("_")[0]]
        if ba is None or bb is None or P[ba] is None or P[bb] is None:
            continue
        if a not in set(P[ba]["model"]) or b_ not in set(P[bb]["model"]):
            continue
        r = paired(P[ba], a, P[bb], b_)
        if r:
            print(f"  paired {a} ({ba}) - {b_} ({bb}): {r}")
