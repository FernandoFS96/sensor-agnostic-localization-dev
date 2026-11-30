"""Sensor-position error of the geometry stage (ctxreg, spatial.ctx_geometry=true).

For every held-out transit, the context is the first n points of another transit
of the same deployment (the calibration protocol, same donors as ctx_controls.py);
the model's geometry stage estimates the sensor positions, which are compared
with the true ones. Reports the error per sensor (median, mean, 90th percentile,
in m) and the coverage of the per-axis 90% interval.

Classical reference on B3 (section 8 of the notes, `b3_classical`): median
sensor-position error 606 m from 10 consecutive points, 11.4 m from 40
consecutive, 9.9 m from 40 scattered.

Usage: geo_eval.py --data-dir <B3 split> --models label=ckpt [...] [--ns 10,20,40,50]
       [--max-gids 200] --tag <name>
"""
import argparse
import os
import sys

import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402


@t.no_grad()
def geometry_errors(b, D, own, n, dev, batch=256, start=None):
    """(N, S) sensor-position errors in m and (N, S, 2) within-90%-interval flags.
    start: None (first n points of the donor) or (N,) window starts."""
    model = b["model"]
    if not getattr(model, "ctx_geometry", False):
        raise SystemExit("this checkpoint has no geometry stage (spatial.ctx_geometry=false)")
    ym, ys = b["ym"], b["ys"]
    N = len(D["gid"])
    err = np.empty((N, D["SP"].shape[1]), np.float32)
    inside = np.empty((N, D["SP"].shape[1], 2), bool)
    for a in range(0, N, batch):
        idx = np.arange(a, min(a + batch, N))
        o = own[idx]
        w = np.arange(n)[None] + (0 if start is None else start[idx][:, None])
        cx = D["X"][o[:, None], w].to(dev)
        cy = ((D["Y"][o[:, None], w].to(dev)) - ym) / ys
        pos, std = model.estimate_geometry(cx, cy)
        d = pos - D["SP"][idx, :, :2].to(dev)
        err[idx] = d.norm(dim=-1).cpu().numpy()
        inside[idx] = (d.abs() <= 1.645 * std).cpu().numpy()
    return err, inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="label=checkpoint")
    ap.add_argument("--pools", default="val,test")
    ap.add_argument("--max-gids", type=int, default=200, help="first N deployments of each pool (0 = all)")
    ap.add_argument("--ns", default="10,20,40,50")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ctx-start", choices=("first", "random"), default="first",
                    help="calibration window from the donor's first point or from a random start")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "output/eval_paper/context_diag"))
    A = ap.parse_args()
    dev = t.device("cuda" if t.cuda.is_available() else "cpu")
    D = C.load(A.data_dir, A.pools.split(","), A.max_gids)
    own, _ = C.donors(D)
    keep = own >= 0
    print(f"[{A.tag}] {len(D['gid'])} transits, {len(set(D['gid']))} deployments; "
          f"classical reference (median): 10 consecutive 606 m, 40 consecutive 11.4 m; "
          f"window start {A.ctx_start}", flush=True)
    save = {}
    for spec in A.models:
        lbl, path = spec.split("=", 1)
        b = C.E.load_model(path, dev)
        for n in (int(z) for z in A.ns.split(",")):
            start = None
            if A.ctx_start == "random":
                start = np.random.default_rng([n, 4242]).integers(0, D["X"].shape[1] - n + 1, size=len(own))
            err, inside = geometry_errors(b, D, np.where(keep, own, 0), n, dev, start=start)
            e = err[keep]
            print(f"  {lbl:10s} n={n:2d}  sensor error median {np.median(e):7.2f}  mean {e.mean():7.2f}  "
                  f"p90 {np.percentile(e, 90):7.2f} m   90% interval covers {inside[keep].mean():.3f}", flush=True)
            save[f"{lbl}__n{n}__err"] = err
        del b
    os.makedirs(A.out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(A.out_dir, f"{A.tag}.npz"), **save)


if __name__ == "__main__":
    main()
