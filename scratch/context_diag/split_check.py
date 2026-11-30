"""Validation-vs-test split check and deployment-bootstrap intervals (20 Nov 2026, notes 13.22).

Reads per_transit.npz files written by eval_calibration.py --save-per-transit. Per model: each deployment's
error = mean over its transits, eval seeds and training seeds (the deployment is the independent unit);
then the mean over deployments with a 95% bootstrap interval (2000 resamples of deployments), for the pooled
held-out set (val + test, as reported so far), val only and test only, and the val - test difference
(independent deployments: bootstrap each side). Also median and p90 over transits.
Usage: split_check.py <per_transit.npz> ... [--metric mae|late40|after_ctx] [--theta 0.1]
"""
import argparse
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+")
ap.add_argument("--metric", default="mae"); ap.add_argument("--theta", type=float, default=None)
ap.add_argument("--boot", type=int, default=2000)
A = ap.parse_args()
rng = np.random.default_rng(0)


def boot_mean(v, B):
    idx = rng.integers(0, len(v), (B, len(v)))
    return v[idx].mean(1)


for f in A.files:
    Z = np.load(f); keep = np.ones(len(Z["mae"]), bool)
    if A.theta is not None:
        keep &= np.isclose(Z["theta"], A.theta)
    print(f"== {f} (n_ctx {int(Z['n_ctx'])}, metric {A.metric}" + (f", theta {A.theta}" if A.theta is not None else "") + ")")
    for m in dict.fromkeys(Z["model"][keep].tolist()):
        k = keep & (Z["model"] == m)
        per = defaultdict(list); pool = {}
        for g, p, v in zip(Z["gid"][k], Z["pool"][k], Z[A.metric][k]):
            per[int(g)].append(float(v)); pool[int(g)] = str(p)
        gids = np.array(list(per)); dep = np.array([np.mean(per[g]) for g in gids]); pl = np.array([pool[g] for g in gids])
        out = []
        bs = {}
        for name, sel in (("pooled", np.ones(len(gids), bool)), ("val", pl == "val"), ("test", pl == "test")):
            v = dep[sel]; b = boot_mean(v, A.boot); bs[name] = b
            out.append(f"{name} {v.mean():6.2f} [{np.percentile(b, 2.5):5.2f}, {np.percentile(b, 97.5):5.2f}] ({sel.sum()} dep.)")
        d = bs["val"] - bs["test"]
        tv = Z[A.metric][k]
        print(f"  {m:8s} " + " | ".join(out) + f" | val - test {np.mean(dep[pl == 'val']) - np.mean(dep[pl == 'test']):+5.2f} "
              f"[{np.percentile(d, 2.5):+5.2f}, {np.percentile(d, 97.5):+5.2f}] | transit median {np.median(tv):5.2f} p90 {np.percentile(tv, 90):6.2f}", flush=True)
