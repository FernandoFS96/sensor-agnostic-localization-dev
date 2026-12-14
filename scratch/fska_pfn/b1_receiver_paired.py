"""Paired analysis of the FSKA receiver pilot on tone B1 (notes/fska_pfn/receiver_b1_pilot.md, 9 Dec 2026).

Reads the per-transit point errors written by acoustic_regressor.py train --save-per-transit for the four arms
(kernel softmax | fska x projections learned | fixed), checks that every arm scored the same validation transits
(deployment, channel option, transit index), and reports the horizontal MAE over target points 11-50:
per deployment the mean over its transits, then the mean over deployments, overall and for the interpolation and
extrapolation layout groups. Paired differences use 2,000 bootstrap resamples of deployments (seed 0), the same
resampled indices for every arm and contrast within a group. Intervals describe deployment variation for these
fitted models (training seed 0); they do not include training-seed variability.

Optionally (--reference) scores archived 80k-step checkpoints of the standard recipe on the same validation transits
for context; they are not budget-matched.

    python scratch/fska_pfn/b1_receiver_paired.py --runs output/fska_pfn/b1_receiver_v1/runs \
        --out output/fska_pfn/b1_receiver_v1/analysis/paired [--reference]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ARMS = [("softmax", "learned"), ("softmax", "fixed"), ("fska", "learned"), ("fska", "fixed")]
NAME = {("softmax", "learned"): "softmax", ("softmax", "fixed"): "softmax, Q/K removed + fixed V",
        ("fska", "learned"): "FSKA", ("fska", "fixed"): "FSKA, Q/K removed + fixed V"}
KEY = {a: f"{a[0]}_{a[1]}" for a in ARMS}
CONTRASTS = [
    ("simplified softmax - standard softmax", {"softmax_fixed": 1, "softmax_learned": -1}),
    ("simplified FSKA - FSKA with learned projections", {"fska_fixed": 1, "fska_learned": -1}),
    ("simplified FSKA - simplified softmax", {"fska_fixed": 1, "softmax_fixed": -1}),
    ("simplified FSKA - standard softmax", {"fska_fixed": 1, "softmax_learned": -1}),
    ("FSKA with learned projections - standard softmax (kernel change only)", {"fska_learned": 1, "softmax_learned": -1}),
    ("interaction: (simplified FSKA - FSKA) - (simplified softmax - softmax)",
     {"fska_fixed": 1, "fska_learned": -1, "softmax_fixed": -1, "softmax_learned": 1}),
]


def per_deployment(E, gid, first=10):
    """Mean over target points first+1..50 per transit, then over each deployment's transits -> (gids, values)."""
    tr = E[:, first:].mean(1)
    g = np.unique(gid)
    idx = np.searchsorted(g, gid)
    return g, np.bincount(idx, tr) / np.bincount(idx)


def reference_errors(cache, runs_meta):
    """Point errors on the validation cache of the archived 80k checkpoints (standard recipe)."""
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
    import torch as t
    import acoustic_regressor as AR
    A = argparse.Namespace(encoder="set", pos_code="raw", d=256, layers=6, loss="euclid", tokenizer="mlp", no_ffn=False,
                           summary="readout", attn="softmax", proj="learned", spectral_pairs=32, spectral_flow_depth=3,
                           spectral_flow_hidden=32, spectral_eval_seed=173, value_seed=0, seed=0, pos_err=0.0,
                           frame="centroid", aug="rot")
    dev = t.device("cuda" if t.cuda.is_available() else "cpu")
    D = AR.load_pool(cache, "val", "raw", dev, fdev=t.device("cpu"))
    out = {}
    for label, path, prefix in runs_meta:
        net = AR.Net(A, 201, 10)
        net.load_state_dict({prefix + k: v for k, v in t.load(path, map_location="cpu").items()}, strict=True)
        net.to(dev).eval()
        out[label] = (AR.predict(net, D, A)[0], D["gid"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1/runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1/analysis/paired"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", action="store_true", help="also score the archived 80k checkpoints on validation")
    ap.add_argument("--cache", default=os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1/raw_cache"))
    A = ap.parse_args()
    os.makedirs(os.path.dirname(A.out), exist_ok=True)

    Z, meta = {}, {}
    for arm in ARMS:
        tag = f"acoustic_raw_b1rx_{arm[0]}_{arm[1]}"
        Z[KEY[arm]] = np.load(os.path.join(A.runs, f"per_transit_{tag}.npz"))
        meta[KEY[arm]] = json.load(open(os.path.join(A.runs, f"run_{tag}.json")))
    ref = Z[KEY[ARMS[0]]]
    for k, z in Z.items():                                  # identical validation transits in identical order
        for f in ("gid", "theta", "transit", "pool"):
            if not np.array_equal(z[f], ref[f]):
                raise SystemExit(f"{k}: field {f} differs from the standard softmax arm")
        if set(np.unique(z["pool"])) != {"val"}:
            raise SystemExit(f"{k}: scored pools {set(np.unique(z['pool']))}, expected validation only")
    region = {int(g): r for g, r in zip(ref["gid"], ref["region"])}

    errs = {k: z["point_err_m"].astype(np.float64) for k, z in Z.items()}
    if A.reference:
        b1 = os.path.join(ROOT, "output/eval_paper/baselines/b1")
        R = reference_errors(A.cache, [("archived 80k, seed 0", os.path.join(b1, "acoustic_raw.pt"), "body."),
                                       ("archived 80k, seed 1", os.path.join(b1, "acoustic_raw_s1.pt"), "")])
        for label, (E, g) in R.items():
            if not np.array_equal(g, ref["gid"]):
                raise SystemExit("reference: different validation transits")
            errs[label] = E.astype(np.float64)

    deps = {}
    for k, E in errs.items():
        g, v = per_deployment(E, ref["gid"])
        deps[k] = v
    gids = g
    groups = {"all": np.ones(len(gids), bool), "interp": np.array([region[int(x)] == "interp" for x in gids]),
              "extrap": np.array([region[int(x)] == "extrap" for x in gids])}
    rng = np.random.default_rng(A.seed)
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
                         "p90_point": float(np.percentile(pts, 90)), "within_5m": float((pts < 5).mean()),
                         "deployments": int(m.sum())})
        for cname, w in CONTRASTS:
            x = sum(c * deps[k][m] for k, c in w.items())
            b = x[bi].mean(1)
            rows.append({"group": name, "quantity": cname, "kind": "paired", "value": x.mean(),
                         "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5),
                         "frac_deployments_negative": float((x < 0).mean()), "deployments": int(m.sum())})

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(A.out + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)
    f2 = lambda v: f"{v:+.3f}"
    lines = [f"Validation deployments: {len(gids)} ({groups['interp'].sum()} interpolation, {groups['extrap'].sum()} "
             f"extrapolation layouts), 6 transits each, target points 11-50; bootstrap {A.boot} deployment resamples, "
             f"seed {A.seed}, shared across arms and contrasts. Training seed 0 for every arm.", "",
             "| arm | parameters | train min | peak GPU GiB | MAE all [95%] | interp | extrap | median point | P90 point |",
             "|---|---|---|---|---|---|---|---|---|"]
    get = {(r["group"], r["quantity"], r["kind"]): r for r in rows}
    for k in list(deps):
        r = get[("all", k, "mae")]
        mm = meta.get(k)
        size = f"{mm['parameters'] / 1e6:.2f} M" if mm else "4.92 M"
        lines.append(f"| {NAME.get(tuple(k.split('_')), k)} | {size} | {mm['train_minutes']:.0f} | {mm['peak_gpu_gib']:.2f} | "
                     if mm else f"| {k} | {size} | – | – | ")
        lines[-1] += (f"{r['value']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | {get[('interp', k, 'mae')]['value']:.3f} | "
                      f"{get[('extrap', k, 'mae')]['value']:.3f} | {r['median_point']:.2f} | {r['p90_point']:.2f} |")
    lines += ["", "| paired difference [m] | all | interp | extrap | deployments < 0 (all) |", "|---|---|---|---|---|"]
    for cname, _ in CONTRASTS:
        c = [get[(g, cname, "paired")] for g in ("all", "interp", "extrap")]
        lines.append(f"| {cname} | " + " | ".join(f"{f2(r['value'])} [{f2(r['lo'])}, {f2(r['hi'])}]" for r in c)
                     + f" | {c[0]['frac_deployments_negative']:.2f} |")
    open(A.out + ".md", "w").write("\n".join(lines) + "\n")
    json.dump({"rows": rows, "boot": A.boot, "seed": A.seed, "deployments": int(len(gids)),
               "meta": {k: {kk: v[kk] for kk in ("parameters", "train_minutes", "peak_gpu_gib", "audit")}
                        for k, v in meta.items()}}, open(A.out + ".json", "w"), indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
