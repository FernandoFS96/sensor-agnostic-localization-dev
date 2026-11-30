"""Where does the geometry tail come from, and does a better geometry stage help? (evaluation only)

For held-out transits with the calibration protocol (first n points of another
transit, donors as ctx_controls.py):
  1. mirror test: the calibration points of a nearly straight transit cannot tell a
     sensor from its reflection across the transit line. For every sensor whose
     estimate is off by more than 20 m, compare the error with the error against
     the true position reflected across the calibration points' principal axis;
  2. straightness: geometry and localization error binned by the calibration
     points' straightness (smallest / largest singular value of the centred
     calibration positions);
  3. hybrid (with --swap): the localizer of --ckpt with the geometry stage of --swap.

Usage: geo_tail.py --data-dir <B3 split> --ckpt <best.pt> [--swap <best.pt>] [--n 40]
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
def run(model, D, own, n, ym, ys, dev):
    N = len(D["gid"])
    gerr = np.empty((N, D["SP"].shape[1]), np.float32); merr = np.empty_like(gerr)
    loc = np.empty(N); straight = np.empty(N)
    for a in range(0, N, 128):
        idx = np.arange(a, min(a + 128, N))
        o = own[idx]
        cx = D["X"][o, :n].to(dev); cy = (D["Y"][o, :n].to(dev) - ym) / ys
        tx, sp = D["X"][idx].to(dev), D["SP"][idx, :, :2].to(dev)
        pos, _ = model.estimate_geometry(cx, cy)
        gerr[idx] = (pos - sp).norm(dim=-1).cpu().numpy()
        P = D["Y"][o, :n, :2].to(dev).double()
        c = P.mean(1, keepdim=True)
        U, Sv, Vh = t.linalg.svd(P - c, full_matrices=False)
        straight[idx] = (Sv[:, 1] / Sv[:, 0]).cpu().numpy()
        u = Vh[:, 0][:, None, :]                       # principal direction (B, 1, 2)
        r = sp.double() - c
        refl = c + 2 * (r * u).sum(-1, keepdim=True) * u - r   # reflection across the transit line
        merr[idx] = (pos.double() - refl).norm(dim=-1).cpu().numpy()
        mean = model(cx, cy, tx, None)[0]
        loc[idx] = ((mean * ys + ym)[..., :2] - D["Y"][idx][..., :2].to(dev)).norm(dim=-1).mean(1).cpu().numpy()
    return gerr, merr, loc, straight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--swap", default=None)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-gids", type=int, default=200)
    A = ap.parse_args()
    dev = t.device("cuda")
    D = C.load(A.data_dir, ["val", "test"], A.max_gids)
    own, _ = C.donors(D)
    b = C.E.load_model(A.ckpt, dev)
    model, ym, ys = b["model"], b["ym"], b["ys"]
    gerr, merr, loc, st = run(model, D, own, A.n, ym, ys, dev)
    print(f"[geo_tail] {len(D['gid'])} transits, {A.n} calibration points, {os.path.basename(os.path.dirname(os.path.dirname(A.ckpt)))}")
    print(f"  localization MAE {loc.mean():.2f}  median transit {np.median(loc):.2f}; sensor error median {np.median(gerr):.2f} mean {gerr.mean():.2f}")
    big = gerr > 20
    mir = big & (merr < 0.5 * gerr)
    print(f"  sensors off by > 20 m: {big.mean():.4f} of all sensors; of these, closer to the mirror image "
          f"(< half the error): {mir.sum() / max(big.sum(), 1):.3f}; median error vs mirror {np.median(merr[big]):.1f} m "
          f"(vs truth {np.median(gerr[big]):.1f})")
    tm = (mir.sum(1) >= 1)
    print(f"  transits with at least one mirrored sensor: {tm.mean():.4f}, their MAE {loc[tm].mean():.2f}, "
          f"share of the total error {loc[tm].sum() / loc.sum():.3f}")
    print("  by straightness of the calibration points (minor/major singular value): share | sensor median | sensor mean | localization MAE")
    qs = np.quantile(st, [0, .1, .25, .5, .75, 1])
    for lo, hi in zip(qs[:-1], qs[1:]):
        s = (st >= lo) & (st <= hi)
        print(f"    {lo:.3f}-{hi:.3f}  {s.mean():.3f} | {np.median(gerr[s]):7.2f} | {gerr[s].mean():7.2f} | {loc[s].mean():7.2f}")
    if A.swap:
        other = C.E.load_model(A.swap, dev)["model"]
        model.geometry.load_state_dict(other.geometry.state_dict())
        g2, _, l2, _ = run(model, D, own, A.n, ym, ys, dev)
        print(f"  HYBRID (geometry stage of {os.path.basename(os.path.dirname(os.path.dirname(A.swap)))}): "
              f"localization MAE {l2.mean():.2f}  median transit {np.median(l2):.2f}; sensor error median {np.median(g2):.2f} mean {g2.mean():.2f}")


if __name__ == "__main__":
    main()
