"""Is it the number of calibration points or which points? (evaluation only)

Geometry-mode model, calibration protocol with the donor transit's points [a, b),
for several windows; localization MAE and sensor-position error (400 deployments).
Usage: geo_window.py --data-dir <B3 split> --ckpt <best.pt>
"""
import argparse, os, sys
import numpy as np
import torch as t
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--ckpt", required=True)
A = ap.parse_args(); dev = t.device("cuda")
D = C.load(A.data_dir, ["val", "test"], 200); own, _ = C.donors(D)
b = C.E.load_model(A.ckpt, dev); model, ym, ys = b["model"], b["ym"], b["ys"]
N = len(D["gid"])
print(f"[geo_window] {N} transits, {os.path.basename(os.path.dirname(os.path.dirname(A.ckpt)))}")
for lbl, sel in [("first 40 [0,40)", np.arange(0, 40)), ("last 40 [10,50)", np.arange(10, 50)),
                 ("all 50 [0,50)", np.arange(0, 50)), ("first 45", np.arange(0, 45)),
                 ("every other 25 of 50", np.arange(0, 50, 2)), ("first 25", np.arange(0, 25)),
                 ("40 of 50 in shuffled order", np.random.default_rng(0).permutation(50)[:40])]:
    loc = np.empty(N); ge = np.empty((N, D["SP"].shape[1]))
    with t.no_grad():
        for a in range(0, N, 128):
            idx = np.arange(a, min(a + 128, N)); o = own[idx]
            cx = D["X"][o][:, sel].to(dev); cy = (D["Y"][o][:, sel].to(dev) - ym) / ys
            pos, _ = model.estimate_geometry(cx, cy)
            ge[idx] = (pos - D["SP"][idx, :, :2].to(dev)).norm(dim=-1).cpu().numpy()
            mean = model(cx, cy, D["X"][idx].to(dev), None)[0]
            loc[idx] = ((mean * ys + ym)[..., :2] - D["Y"][idx][..., :2].to(dev)).norm(dim=-1).mean(1).cpu().numpy()
    print(f"  {lbl:28s} localization {loc.mean():7.2f} (median transit {np.median(loc):5.2f})  sensor median {np.median(ge):6.2f} mean {ge.mean():7.2f}")
