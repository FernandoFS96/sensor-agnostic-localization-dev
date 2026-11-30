"""Where does a geometry-mode model's localization error come from? (evaluation only)

For held-out transits with the calibration protocol (first n points of another
transit, donors as ctx_controls.py), compares:
  as trained      the model with its own estimated sensor positions;
  true geometry   the same model with the geometry stage's positions replaced by
                  the true ones (its own variances kept, so the uncertainty input
                  stays in distribution);
and bins the localization error by the transit's geometry error (median and
maximum sensor-position error of the estimate).

Usage: geo_diag.py --data-dir <B3 split> --ckpt <best.pt> [--n 40] [--max-gids 200]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-gids", type=int, default=200)
    A = ap.parse_args()
    dev = t.device("cuda")
    D = C.load(A.data_dir, ["val", "test"], A.max_gids)
    own, _ = C.donors(D)
    b = C.E.load_model(A.ckpt, dev)
    model, ym, ys = b["model"], b["ym"], b["ys"]
    assert getattr(model, "ctx_geometry", False)
    orig = model._geometry
    N = len(D["gid"])
    loc = {"as trained": np.empty(N), "true geometry": np.empty(N)}
    gmed, gmax = np.empty(N), np.empty(N)
    with t.no_grad():
        for a in range(0, N, 128):
            idx = np.arange(a, min(a + 128, N))
            o = own[idx]
            cx = D["X"][o, :A.n].to(dev); cy = (D["Y"][o, :A.n].to(dev) - ym) / ys
            tx, sp = D["X"][idx].to(dev), D["SP"][idx].to(dev)
            Y = D["Y"][idx][..., :2].to(dev)
            pos, _ = model.estimate_geometry(cx, cy)
            e = (pos - sp[..., :2]).norm(dim=-1)
            gmed[idx] = e.median(1).values.cpu().numpy(); gmax[idx] = e.max(1).values.cpu().numpy()
            for mode in loc:
                if mode == "true geometry":
                    def fake(context_x, context_y, context_mask, kpm, sp=sp):
                        _, var, c_src = orig(context_x, context_y, context_mask, kpm)
                        tgt = (sp[..., :2] - model.y_mean[:2] - c_src[:, None] * model.y_std[:2]) / model.pos_scale
                        return tgt, var, c_src
                    model._geometry = fake
                mean = model(cx, cy, tx, None)[0]
                model._geometry = orig
                loc[mode][idx] = ((mean * ys + ym)[..., :2] - Y).norm(dim=-1).mean(1).cpu().numpy()
    print(f"[geo_diag] {N} transits, {len(set(D['gid']))} deployments, {A.n} calibration points")
    for k, v in loc.items():
        print(f"  {k:14s} localization MAE {v.mean():7.2f}  median transit {np.median(v):6.2f} m")
    print("  by the estimate's MEDIAN sensor error  (share of transits | MAE as trained | MAE true geometry)")
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 50), (50, 1e9)):
        s = (gmed >= lo) & (gmed < hi)
        if s.any():
            print(f"    {lo:>3}-{hi if hi < 1e9 else 'inf':>3} m  {s.mean():6.3f} | {loc['as trained'][s].mean():8.2f} | {loc['true geometry'][s].mean():8.2f}")
    print("  by the estimate's MAXIMUM sensor error")
    for lo, hi in ((0, 10), (10, 20), (20, 50), (50, 100), (100, 1e9)):
        s = (gmax >= lo) & (gmax < hi)
        if s.any():
            print(f"    {lo:>3}-{hi if hi < 1e9 else 'inf':>3} m  {s.mean():6.3f} | {loc['as trained'][s].mean():8.2f} | {loc['true geometry'][s].mean():8.2f}")


if __name__ == "__main__":
    main()
