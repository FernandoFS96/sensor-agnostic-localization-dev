"""Why the geometry stage's sensor-position error rises from 30 to 50 calibration points (22 Nov 2026, notes 13.29).

Evaluation only, same transits and donors as geo_eval.py. For calibration windows [a, a+n) of the donor transit
(sizes from the first point, and same-size windows at later starts), reports per model:
  - median sensor-position error (as geo_eval.py),
  - translation: error of the estimated array centroid (the common offset of all sensors),
  - shape: median sensor error after removing that common offset (the layout itself),
  - median distance from the context points' centroid to the true array centroid (the frame origin the stage
    predicts from), and from the window's points to the array (how far the calibration points are),
  - the median predicted sd (per axis) and 90% coverage.
Usage: geo_window_diag.py --data-dir <B3 split> --models label=ckpt [...] [--max-gids 200] --tag <name>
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

WINDOWS = [(0, 20), (0, 30), (0, 40), (0, 50), (10, 30), (20, 30), (10, 40), (0, 45), (5, 45)]


@t.no_grad()
def estimate(b, D, own, a0, n, dev, batch=256):
    model, ym, ys = b["model"], b["ym"], b["ys"]
    N, S = len(D["gid"]), D["SP"].shape[1]
    pos = np.empty((N, S, 2), np.float32); sd = np.empty((N, S, 2), np.float32)
    for a in range(0, N, batch):
        idx = np.arange(a, min(a + batch, N)); o = own[idx]
        w = a0 + np.arange(n)[None]
        cx = D["X"][o[:, None], w].to(dev)
        cy = ((D["Y"][o[:, None], w].to(dev)) - ym) / ys
        p, s = model.estimate_geometry(cx, cy)
        pos[idx] = p.cpu().numpy(); sd[idx] = s.cpu().numpy()
    return pos, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--pools", default="val,test"); ap.add_argument("--max-gids", type=int, default=200)
    ap.add_argument("--tag", required=True)
    A = ap.parse_args()
    dev = t.device("cuda" if t.cuda.is_available() else "cpu")
    D = C.load(A.data_dir, A.pools.split(","), A.max_gids)
    own, _ = C.donors(D); keep = own >= 0; own = np.where(keep, own, 0)
    SP = D["SP"][..., :2].numpy(); Y = D["Y"][..., :2].numpy()
    arr = SP.mean(1)                                                   # (N, 2) true array centroid
    print(f"[{A.tag}] {keep.sum()} transits, {len(set(np.asarray(D['gid'])[keep].tolist()))} deployments", flush=True)
    geo = {}
    for a0, n in WINDOWS:
        cyw = Y[own][:, a0:a0 + n]                                     # (N, n, 2) donor window positions
        d_frame = np.linalg.norm(cyw.mean(1) - arr, axis=-1)[keep]
        d_pts = np.linalg.norm(cyw - arr[:, None], axis=-1)[keep]
        geo[(a0, n)] = (np.median(d_frame), np.median(d_pts), np.median(d_pts.min(1)))
    print("  window      | context centroid to array | window points to array (median, closest point)")
    for (a0, n), (f, p, m) in geo.items():
        print(f"  [{a0:2d},{a0 + n:2d})     | {f:7.0f} m                 | {p:6.0f} m, closest {m:5.0f} m")
    for spec in A.models:
        lbl, path = spec.split("=", 1)
        b = C.E.load_model(path, dev)
        for a0, n in WINDOWS:
            pos, sd = estimate(b, D, own, a0, n, dev)
            d = pos - SP
            err = np.linalg.norm(d, axis=-1)[keep]
            off = d.mean(1, keepdims=True)                             # common offset of the array
            trans = np.linalg.norm(off[:, 0], axis=-1)[keep]
            shape = np.linalg.norm(d - off, axis=-1)[keep]
            cov = (np.abs(d) <= 1.645 * sd)[keep].mean()
            print(f"  {lbl:6s} [{a0:2d},{a0 + n:2d})  sensor median {np.median(err):6.2f}  translation median "
                  f"{np.median(trans):6.2f}  shape median {np.median(shape):6.2f}  | predicted sd median "
                  f"{np.median(sd[keep]):5.2f}  90% cover {cov:.3f}", flush=True)
        del b


if __name__ == "__main__":
    main()
