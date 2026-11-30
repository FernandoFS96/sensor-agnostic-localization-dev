"""Two-stage reference for B3 (evaluation only): classical calibration + a localizer given positions.

For held-out transits with the calibration protocol (first n points of another
transit, donors as ctx_controls.py), the sensor positions are estimated by the
classical linear least squares of scripts/eval/b3_classical.py (first-arrival
ranges X[..., :10] in km, known source positions of the calibration points) and
passed to a model that takes sensor positions (e.g. the step-1 model trained with
position error). Reports the localization error with the true and the classical
positions, overall and by the straightness of the calibration points (same bins
as geo_tail.py), and optionally a geometry-mode model on the same transits.

Usage: geo_classical.py --data-dir <B3 split> --ckpt <positions model best.pt> [--geo <geometry best.pt>] [--n 40]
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
from b3_classical import est_sensors  # noqa: E402


def straightness(P):
    s = np.linalg.svd(P - P.mean(0), compute_uv=False)
    return s[1] / s[0]


@t.no_grad()
def localize(model, D, own, n, ym, ys, dev, SP=None):
    N = len(D["gid"]); loc = np.empty(N)
    for a in range(0, N, 128):
        idx = np.arange(a, min(a + 128, N))
        o = own[idx]
        cx = D["X"][o, :n].to(dev); cy = (D["Y"][o, :n].to(dev) - ym) / ys
        tx = D["X"][idx].to(dev)
        sp = None if SP is None else SP[idx].to(dev)
        mean = model(cx, cy, tx, None, sensor_pos=sp)[0]
        loc[idx] = ((mean * ys + ym)[..., :2] - D["Y"][idx][..., :2].to(dev)).norm(dim=-1).mean(1).cpu().numpy()
    return loc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--geo", default=None)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-gids", type=int, default=200)
    A = ap.parse_args()
    dev = t.device("cuda")
    D = C.load(A.data_dir, ["val", "test"], A.max_gids)
    own, _ = C.donors(D)
    N, S = len(D["gid"]), D["SP"].shape[1]
    est = D["SP"].clone()
    st = np.empty(N)
    for i in range(N):
        P = D["Y"][own[i], :A.n, :2].double().numpy()
        r = D["X"][own[i], :A.n, :S].double().numpy() * 1000.0
        est[i, :, :2] = t.from_numpy(est_sensors(P, r)).float()
        st[i] = straightness(P)
    gerr = (est[..., :2] - D["SP"][..., :2]).norm(dim=-1).numpy()
    print(f"[geo_classical] {N} transits, {A.n} calibration points; classical sensor error "
          f"median {np.median(gerr):.2f} mean {gerr.mean():.2f} p90 {np.percentile(gerr, 90):.2f} m")
    b = C.E.load_model(A.ckpt, dev)
    res = {"true positions": localize(b["model"], D, own, A.n, b["ym"], b["ys"], dev, D["SP"]),
           "classical positions": localize(b["model"], D, own, A.n, b["ym"], b["ys"], dev, est)}
    if A.geo:
        g = C.E.load_model(A.geo, dev)
        res["learned geometry"] = localize(g["model"], D, own, A.n, g["ym"], g["ys"], dev)
    for k, v in res.items():
        print(f"  {k:20s} localization MAE {v.mean():8.2f}  median transit {np.median(v):6.2f} m")
    print("  by straightness (minor/major singular value): share | classical sensor median | " + " | ".join(res))
    qs = np.quantile(st, [0, .1, .25, .5, .75, 1])
    for lo, hi in zip(qs[:-1], qs[1:]):
        s = (st >= lo) & (st <= hi)
        print(f"    {lo:.3f}-{hi:.3f}  {s.mean():.3f} | {np.median(gerr[s]):7.2f} | "
              + " | ".join(f"{v[s].mean():7.2f}" for v in res.values()))


if __name__ == "__main__":
    main()
