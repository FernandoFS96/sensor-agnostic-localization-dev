"""Paired, deployment-level comparison of eval_calibration.py --save-per-transit outputs
(4 Dec 2026, notes/fska_pfn/experiments.md, "Estimate differences and report the decision").

Each condition is one evaluator output directory (per_transit.npz), named on the command line. For every
condition and model label, per deployment: the mean over its transits, evaluation draws and training seeds of the
horizontal MAE (mae_h, m), the joint horizontal Gaussian NLL (nll_h) and the area of the nominal 90% ellipse
(area90, m^2), and the sums of the 90% ellipse hits and of the scored points (coverage = hits / points). Reported:
the mean over deployments with a 95% interval from resampling deployments with replacement (the same indices for
every model and condition; coverage recomputed from hits and counts in each draw), the deployment median and 90th
percentile of the MAE, and, against a reference model, the paired difference (model - reference) per condition
and, for each contrast A:B, the change model_B - model_A and its difference from the reference's,
(model_B - model_A) - (ref_B - ref_A). The interval describes deployment variation given the fitted models.

Pairing is verified before anything is computed: within a condition every model has the same targets (eval draw,
deployment, trajectory) with the same point counts, donors (deployment, trajectory) and window starts; the
conditions of a contrast have the same targets, and the same donor trajectories unless one of them has no fixes
or foreign donors. Training seeds: a model's rows for one target are averaged over its training seeds (every
target must have the same seeds); with several seeds the per-seed MAE is also printed.

    python scripts/eval/paired_transits.py --cond nominal=<dir> d0=<dir> h1=<dir> \
        --models softmax stationary_rff fska --ref softmax --contrast d0:h1 --out <dir>/paired
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

METRICS = ("mae_h", "nll_h", "area90")
NEED = {"model", "train_seed", "eval_seed", "gid", "traj", "n_pts", "hit90", "donor_gid", "donor_traj",
        "win_start", *METRICS}


def load(path, train_seed=None):
    Z = np.load(os.path.join(path, "per_transit.npz"))
    miss = NEED - set(Z.files)
    if miss:
        raise SystemExit(f"{path}: per_transit.npz lacks {sorted(miss)} (rerun eval_calibration.py --save-per-transit)")
    Z = {k: Z[k] for k in Z.files}
    if train_seed is not None:                       # one training seed only (per-row arrays)
        keep = Z["train_seed"] == train_seed
        if not keep.any():
            raise SystemExit(f"{path}: no rows of training seed {train_seed}")
        n = len(keep)
        Z = {k: (v[keep] if getattr(v, "ndim", 0) >= 1 and len(v) == n else v) for k, v in Z.items()}
    Z["nofix_or_foreign"] = int(Z["n_ctx"]) == 0 or bool((Z.get("condition", np.array([""])) == "foreign").any())
    return Z


def model_view(Z, model, where):
    """Per target (eval seed, deployment, trajectory), sorted: metrics averaged over the training seeds, hits and
    points summed over them, and the pairing information (donor deployment and trajectory, window start, points)."""
    k = np.flatnonzero(Z["model"] == model)
    if not k.size:
        raise SystemExit(f"{where}: no rows for model {model!r} (has {sorted(set(Z['model'].tolist()))})")
    tgt = defaultdict(list)
    for i in k:
        tgt[(int(Z["eval_seed"][i]), int(Z["gid"][i]), int(Z["traj"][i]))].append(i)
    keys = sorted(tgt)
    seeds = {tuple(sorted(int(Z["train_seed"][i]) for i in tgt[key])) for key in keys}
    if len(seeds) != 1:
        raise SystemExit(f"{where}: model {model} has different training seeds for different targets")
    seeds = next(iter(seeds))
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"{where}: model {model} has duplicate rows for a target")
    pair = []
    for key in keys:
        p = {(int(Z["donor_gid"][i]), int(Z["donor_traj"][i]), int(Z["win_start"][i]), int(Z["n_pts"][i])) for i in tgt[key]}
        if len(p) != 1:
            raise SystemExit(f"{where}: model {model}, target {key}: training seeds saw different donors")
        pair.append(next(iter(p)))
    v = {m: np.array([Z[m][tgt[key]].mean() for key in keys]) for m in METRICS}
    v["hit90"] = np.array([Z["hit90"][tgt[key]].sum() for key in keys], float)
    v["n_pts"] = np.array([Z["n_pts"][tgt[key]].sum() for key in keys], float)
    per_seed = {s: float(np.mean([Z["mae_h"][i] for key in keys for i in tgt[key] if int(Z["train_seed"][i]) == s]))
                for s in seeds}
    ck = Z.get("ckpt_seed")
    ck_seeds = sorted({int(ck[i]) for i in k}) if ck is not None else None
    return {"keys": keys, "pair": pair, "v": v, "seeds": seeds, "per_seed": per_seed, "ckpt_seeds": ck_seeds}


def by_deployment(view):
    """Per deployment (sorted ids): means of METRICS over its targets, sums of hits and points."""
    g = np.array([key[1] for key in view["keys"]])
    gids, inv = np.unique(g, return_inverse=True)
    cnt = np.bincount(inv)
    out = {m: np.bincount(inv, weights=view["v"][m]) / cnt for m in METRICS}
    out.update({m: np.bincount(inv, weights=view["v"][m]) for m in ("hit90", "n_pts")})
    return gids, out


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", nargs="+", required=True, help="name=<evaluator output dir> per condition")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ref", required=True, help="reference model label for the paired differences")
    ap.add_argument("--contrast", nargs="*", default=[], help="A:B condition pairs: changes B - A and their differences")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    ap.add_argument("--train-seed", type=int, default=None,
                    help="use only the rows of this training seed (per-seed paired differences)")
    ap.add_argument("--out", default=None, help="output prefix: <out>.csv (long format), <out>.md, <out>.json")
    A = ap.parse_args()
    if A.ref not in A.models:
        A.models = [A.ref] + A.models
    conds = dict(c.split("=", 1) for c in A.cond)
    for c in A.contrast:
        a, b = c.split(":")
        if a not in conds or b not in conds:
            raise SystemExit(f"--contrast {c}: unknown condition")

    # ---- load and verify the pairing -------------------------------------------------------------------------
    V, DEP, NOFIX = {}, {}, {}
    gid_ref = None
    for cn, path in conds.items():
        Z = load(path, A.train_seed)
        NOFIX[cn] = Z["nofix_or_foreign"]
        views = {m: model_view(Z, m, f"{cn} ({path})") for m in A.models}
        r = views[A.ref]
        for m, vw in views.items():
            if vw["keys"] != r["keys"]:
                raise SystemExit(f"{cn}: model {m} and {A.ref} score different targets")
            if vw["pair"] != r["pair"]:
                raise SystemExit(f"{cn}: model {m} and {A.ref} have different donors, window starts or point counts")
        for m, vw in views.items():
            V[cn, m] = vw
            gids, DEP[cn, m] = by_deployment(vw)
            if gid_ref is None:
                gid_ref = gids
            elif not np.array_equal(gids, gid_ref):
                raise SystemExit(f"{cn}: other deployments than the first condition")
        print(f"[paired] {cn}: {len(r['keys'])} targets on {len(gid_ref)} deployments, models {A.models} paired "
              f"(donors, windows and point counts identical); training seeds per model "
              f"{ {m: len(V[cn, m]['seeds']) for m in A.models} }")
    for c in A.contrast:
        a, b = c.split(":")
        for m in A.models:
            if V[a, m]["keys"] != V[b, m]["keys"]:
                raise SystemExit(f"contrast {c}: model {m} scores different targets in {a} and {b}")
            if not (NOFIX[a] or NOFIX[b]):
                if [p[:3] for p in V[a, m]["pair"]] != [p[:3] for p in V[b, m]["pair"]]:
                    raise SystemExit(f"contrast {c}: model {m} has different donor trajectories in {a} and {b}")
        print(f"[paired] contrast {c}: same targets" + ("" if (NOFIX[a] or NOFIX[b]) else " and donor trajectories"))

    # ---- bootstrap over deployments --------------------------------------------------------------------------
    D = len(gid_ref)
    rng = np.random.default_rng(A.seed)
    idx = rng.integers(0, D, size=(A.boot, D))
    W = np.stack([np.bincount(r, minlength=D) for r in idx]).astype(float)           # (boot, D) multiplicities
    rows = []                                                                        # long format

    def add(cond, model, metric, point, draws=None, **extra):
        lo, hi = ci(draws) if draws is not None else (float("nan"), float("nan"))
        rows.append({"condition": cond, "model": model, "metric": metric, "value": float(point), "lo": lo, "hi": hi,
                     **extra})

    def cov(dep, w=None):
        return (dep["hit90"].sum() / dep["n_pts"].sum()) if w is None else (w @ dep["hit90"]) / (w @ dep["n_pts"])

    for cn in conds:
        ref = DEP[cn, A.ref]
        for m in A.models:
            d = DEP[cn, m]
            for met in METRICS:
                add(cn, m, met, d[met].mean(), W @ d[met] / D)
            add(cn, m, "mae_h_median", np.median(d["mae_h"]), np.median(d["mae_h"][idx], axis=1))
            add(cn, m, "mae_h_p90", np.percentile(d["mae_h"], 90), np.percentile(d["mae_h"][idx], 90, axis=1))
            add(cn, m, "cov90", cov(d), cov(d, W))
            add(cn, m, "cov90_absdev", abs(cov(d) - 0.9), np.abs(cov(d, W) - 0.9))
            if m != A.ref:
                for met in METRICS:
                    dd = d[met] - ref[met]
                    add(cn, m, f"diff_{met}", dd.mean(), W @ dd / D, ref=A.ref)
                add(cn, m, "diff_cov90", cov(d) - cov(ref), cov(d, W) - cov(ref, W), ref=A.ref)
            for s, v in V[cn, m]["per_seed"].items():
                add(cn, m, f"mae_h_seed{s}", v)
    for c in A.contrast:
        a, b = c.split(":")
        for m in A.models:
            for met in METRICS:
                ch = DEP[b, m][met] - DEP[a, m][met]
                add(c, m, f"change_{met}", ch.mean(), W @ ch / D)
                if m != A.ref:
                    dd = ch - (DEP[b, A.ref][met] - DEP[a, A.ref][met])
                    add(c, m, f"dod_{met}", dd.mean(), W @ dd / D, ref=A.ref)
            ch_c = cov(DEP[b, m]) - cov(DEP[a, m])
            add(c, m, "change_cov90", ch_c, cov(DEP[b, m], W) - cov(DEP[a, m], W))

    # ---- report ---------------------------------------------------------------------------------------------
    get = {(r["condition"], r["model"], r["metric"]): r for r in rows}
    f = lambda r, p=2: f"{r['value']:.{p}f} [{r['lo']:.{p}f}, {r['hi']:.{p}f}]"
    fs = lambda r, p=2: f"{r['value']:+.{p}f} [{r['lo']:+.{p}f}, {r['hi']:+.{p}f}]"
    lines = [f"Deployments: {D}; bootstrap: {A.boot} deployment resamples, seed {A.seed}; reference {A.ref}. "
             "MAE_h = horizontal Euclidean MAE (m); diff = model - reference, paired by deployment.", "",
             "| condition | model | MAE_h (m) | diff MAE_h | median / P90 (m) | cov90 | diff cov90 | NLL_h | diff NLL_h | 90% area (m^2) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for cn in conds:
        for m in A.models:
            g = lambda met: get[(cn, m, met)]
            dm = fs(g("diff_mae_h")) if m != A.ref else "(reference)"
            dc = fs(g("diff_cov90"), 3) if m != A.ref else ""
            dn = fs(g("diff_nll_h")) if m != A.ref else ""
            lines.append(f"| {cn} | {m} | {f(g('mae_h'))} | {dm} | {g('mae_h_median')['value']:.2f} / "
                         f"{g('mae_h_p90')['value']:.2f} | {f(g('cov90'), 3)} | {dc} | {f(g('nll_h'))} | {dn} | "
                         f"{f(g('area90'), 1)} |")
    if A.contrast:
        lines += ["", "| contrast B - A | model | change MAE_h (m) | vs reference | change cov90 | change NLL_h | vs reference | change area90 (m^2) |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in A.contrast:
            for m in A.models:
                g = lambda met: get[(c, m, met)]
                lines.append(f"| {c} | {m} | {fs(g('change_mae_h'))} | "
                             f"{fs(g('dod_mae_h')) if m != A.ref else '(reference)'} | {fs(g('change_cov90'), 3)} | "
                             f"{fs(g('change_nll_h'))} | {fs(g('dod_nll_h')) if m != A.ref else ''} | "
                             f"{fs(g('change_area90'), 1)} |")
    seeds_line = {m: V[next(iter(conds)), m]["ckpt_seeds"] for m in A.models}
    lines += ["", f"Checkpoint training seeds per model: {seeds_line}"]
    text = "\n".join(lines)
    print(text)
    if A.out:
        os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
        keys = ["condition", "model", "metric", "value", "lo", "hi", "ref"]
        with open(A.out + ".csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, keys); w.writeheader()
            w.writerows([{k: r.get(k, "") for k in keys} for r in rows])
        with open(A.out + ".md", "w") as fh:
            fh.write(text + "\n")
        with open(A.out + ".json", "w") as fh:
            json.dump({"conditions": conds, "models": A.models, "ref": A.ref, "contrast": A.contrast,
                       "boot": A.boot, "seed": A.seed, "deployments": int(D)}, fh, indent=1)
        print(f"[paired] wrote {A.out}.csv / .md / .json")


if __name__ == "__main__":
    main()
