"""Paired analysis of the B1 receiver-attention follow-up at 80k updates (notes/fska_pfn/receiver_b1_80k.md,
10 Dec 2026).

Arms (training seed --seed, validation only):
  A80  simplified FSKA        (--attn fska --proj fixed), 80k updates          output/fska_pfn/b1_receiver_80k/runs
  B80  simplified softmax     (--attn softmax --proj fixed), 80k updates
  C80  standard softmax with inner feed-forward width 857, 80k updates
  A40, B40  the same A and B architectures from the 40k pilot (seed 0)          output/fska_pfn/b1_receiver_v1/runs
  S80  reference: the archived 80k standard softmax (full width) of the same seed, scored here on the same
       validation transits (not trained in this batch)

Every prediction must cover the same validation transits in the same order (deployment id, channel setting,
transit index, pool). Horizontal MAE over target points 11-50: mean over each transit's points, then over each
deployment's transits, then over deployments; overall and for the interpolation / extrapolation layout groups.
95% intervals: the pilot's deployment bootstrap (b1_receiver_paired.py): 2,000 resamples, seed 0, drawn in the
same order, so the same resampled deployments enter every arm and contrast within a group. Intervals are
conditional on the training seed.

    python scratch/fska_pfn/b1_receiver_80k_paired.py [--seed 0]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
import b1_receiver_paired as P                                               # noqa: E402

V1 = os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1")
V80 = os.path.join(ROOT, "output/fska_pfn/b1_receiver_80k")
B1OUT = os.path.join(ROOT, "output/eval_paper/baselines/b1")
NAMES = {"A80": "A: simplified FSKA, 80k", "B80": "B: simplified softmax, 80k",
         "C80": "C: standard softmax, FFN 857, 80k", "A40": "A: simplified FSKA, 40k (pilot)",
         "B40": "B: simplified softmax, 40k (pilot)", "S80": "reference: archived standard softmax, FFN 1024, 80k"}
CONTRASTS = [
    ("A80 - B80 (FSKA gap at 80k)", {"A80": 1, "B80": -1}),
    ("A40 - B40 (FSKA gap at 40k, pilot)", {"A40": 1, "B40": -1}),
    ("(A80 - B80) - (A40 - B40) (change in the gap)", {"A80": 1, "B80": -1, "A40": -1, "B40": 1}),
    ("A80 - C80 (FSKA vs parameter-matched softmax)", {"A80": 1, "C80": -1}),
    ("B80 - C80 (simplified vs parameter-matched softmax)", {"B80": 1, "C80": -1}),
    ("A80 - A40 (budget, FSKA)", {"A80": 1, "A40": -1}),
    ("B80 - B40 (budget, simplified softmax)", {"B80": 1, "B40": -1}),
    ("C80 - S80 (narrowing the feed-forward, vs archived run)", {"C80": 1, "S80": -1}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="training seed of the 80k arms")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    A = ap.parse_args()
    sfx = f"_s{A.seed}" if A.seed else ""
    out = A.out or os.path.join(V80, "analysis", f"paired{sfx}")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    files = {"A80": (os.path.join(V80, "runs"), f"acoustic_raw_b1rx80k_fska_fixed{sfx}"),
             "B80": (os.path.join(V80, "runs"), f"acoustic_raw_b1rx80k_softmax_fixed{sfx}"),
             "C80": (os.path.join(V80, "runs"), f"acoustic_raw_b1rx80k_softmax_learned_ffn857{sfx}")}
    if A.seed == 0:
        files.update({"A40": (os.path.join(V1, "runs"), "acoustic_raw_b1rx_fska_fixed"),
                      "B40": (os.path.join(V1, "runs"), "acoustic_raw_b1rx_softmax_fixed")})
    Z, meta = {}, {}
    for k, (d, tag) in files.items():
        Z[k] = np.load(os.path.join(d, f"per_transit_{tag}.npz"))
        meta[k] = json.load(open(os.path.join(d, f"run_{tag}.json")))
        if int(Z[k]["seed"]) != A.seed:
            raise SystemExit(f"{k}: trained with seed {int(Z[k]['seed'])}, expected {A.seed}")
    for k, mm in meta.items():          # pilot runs predate the compact count: rebuild the arm from its arguments
        if mm["audit"] is not None and "model_compact" not in mm["audit"]:
            sys.path.insert(0, ROOT)
            sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
            import acoustic_regressor as AR
            from src.models.receiver_attn import parameter_audit
            au = parameter_audit(AR.Net(argparse.Namespace(**mm["args"]), 201, 10))
            if au["model"] != mm["audit"]["model"]:
                raise SystemExit(f"{k}: rebuilt arm has {au['model']} parameters, run file {mm['audit']['model']}")
            mm["audit"] = au
    expect_steps = {"A80": 80000, "B80": 80000, "C80": 80000, "A40": 40000, "B40": 40000}
    for k, z in Z.items():
        if int(z["steps"]) != expect_steps[k]:
            raise SystemExit(f"{k}: {int(z['steps'])} updates, expected {expect_steps[k]}")
    ref = Z["A80"]
    for k, z in Z.items():                                  # identical validation transits in identical order
        for f in ("gid", "theta", "transit", "pool", "region"):
            if not np.array_equal(z[f], ref[f]):
                raise SystemExit(f"{k}: field {f} differs from A80")
        if set(np.unique(z["pool"])) != {"val"}:
            raise SystemExit(f"{k}: scored pools {set(np.unique(z['pool']))}, expected validation only")
    errs = {k: z["point_err_m"].astype(np.float64) for k, z in Z.items()}

    # reference: archived 80k standard softmax of the same seed, scored now on the same validation cache
    arch = {0: ("acoustic_raw.pt", "body."), 1: ("acoustic_raw_s1.pt", "")}.get(A.seed)
    if arch is not None:
        R = P.reference_errors(os.path.join(V1, "raw_cache"),
                               [("S80", os.path.join(B1OUT, arch[0]), arch[1])])
        E, g = R["S80"]
        if not np.array_equal(g, ref["gid"]):
            raise SystemExit("reference: different validation transits")
        errs["S80"] = E.astype(np.float64)
        np.savez(os.path.join(os.path.dirname(out), f"reference_S80{sfx}.npz"), point_err_m=E.astype(np.float32),
                 gid=g, checkpoint=os.path.join(B1OUT, arch[0]))

    region = {int(g): r for g, r in zip(ref["gid"], ref["region"])}
    deps = {}
    for k, E in errs.items():
        gids, deps[k] = P.per_deployment(E, ref["gid"])
    groups = {"all": np.ones(len(gids), bool), "interp": np.array([region[int(x)] == "interp" for x in gids]),
              "extrap": np.array([region[int(x)] == "extrap" for x in gids])}
    rng = np.random.default_rng(0)                          # the pilot's resamples (same order and sizes)
    boots = {name: rng.integers(0, m.sum(), size=(A.boot, m.sum())) for name, m in groups.items()}

    rows = []
    for name, m in groups.items():
        bi = boots[name]
        for k, v in deps.items():
            x = v[m]
            pts = errs[k][np.isin(ref["gid"], gids[m])][:, 10:]
            b = x[bi].mean(1)
            rows.append({"group": name, "quantity": k, "kind": "mae", "value": x.mean(), "lo": np.percentile(b, 2.5),
                         "hi": np.percentile(b, 97.5), "median_point": float(np.median(pts)),
                         "p90_point": float(np.percentile(pts, 90)), "deployments": int(m.sum())})
        for cname, w in CONTRASTS:
            if not all(k in deps for k in w):
                continue
            x = sum(c * deps[k][m] for k, c in w.items())
            b = x[bi].mean(1)
            rows.append({"group": name, "quantity": cname, "kind": "paired", "value": x.mean(),
                         "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5),
                         "frac_deployments_negative": float((x < 0).mean()), "deployments": int(m.sum())})

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)
    get = {(r["group"], r["quantity"], r["kind"]): r for r in rows}
    f2 = lambda v: f"{v:+.3f}"
    lines = [f"Validation deployments: {len(gids)} ({groups['interp'].sum()} interpolation, "
             f"{groups['extrap'].sum()} extrapolation layouts), 6 transits each, target points 11-50. Bootstrap "
             f"{A.boot} deployment resamples (seed 0, the pilot's draws), shared across all predictions and contrasts "
             f"within a group. Training seed {A.seed}: intervals are conditional on it.", "",
             "| model | trained parameters | compact parameters | MAE all [95%] | interpolation | extrapolation | "
             "median point | 90th pct point |", "|---|---|---|---|---|---|---|---|"]
    for k in deps:
        r = get[("all", k, "mae")]
        au = meta[k]["audit"] if k in meta else None
        size = (f"{au['model']:,} | {au.get('model_compact', au['model']):,}" if au else "4,923,650 | 4,923,650")
        lines.append(f"| {NAMES[k]} | {size} | {r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | "
                     f"{get[('interp', k, 'mae')]['value']:.3f} | {get[('extrap', k, 'mae')]['value']:.3f} | "
                     f"{r['median_point']:.2f} | {r['p90_point']:.2f} |")
    lines += ["", "| paired difference [m], positive = first worse | all | interpolation | extrapolation | "
                  "deployments < 0 (all) |", "|---|---|---|---|---|"]
    for cname, w in CONTRASTS:
        if ("all", cname, "paired") not in get:
            continue
        c = [get[(g, cname, "paired")] for g in ("all", "interp", "extrap")]
        lines.append(f"| {cname} | " + " | ".join(f"{f2(r['value'])} [{f2(r['lo'])}, {f2(r['hi'])}]" for r in c)
                     + f" | {c[0]['frac_deployments_negative']:.2f} |")
    ac = get[("all", "A80 - C80 (FSKA vs parameter-matched softmax)", "paired")]
    verdict = ("A-C interval entirely above zero: stop after the primary runs" if ac["lo"] > 0 else
               "A-C interval includes zero or lies below it: replicate A and C with seed 1")
    lines += ["", f"Decision rule (seed {A.seed}): A80 - C80 = {f2(ac['value'])} [{f2(ac['lo'])}, {f2(ac['hi'])}] -> "
                  f"{verdict}."]
    open(out + ".md", "w").write("\n".join(lines) + "\n")
    json.dump({"rows": rows, "boot": A.boot, "train_seed": A.seed, "deployments": int(len(gids)),
               "meta": {k: {kk: v.get(kk) for kk in ("parameters", "train_minutes", "peak_gpu_gib", "audit")}
                        for k, v in meta.items()}, "decision": verdict},
              open(out + ".json", "w"), indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
