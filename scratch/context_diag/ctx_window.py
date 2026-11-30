"""Does the model depend on WHERE in the calibration transit its context comes from? (evaluation only)

Calibration protocol (context from another transit of the same deployment, donors
as ctx_controls.py) with the donor's points taken from different windows of the
same size; localization MAE over all 50 target points. Works for models given the
sensor positions and for geometry-mode models. Also prints the transit structure
(median source distance to the array centroid by point index).
Usage: ctx_window.py --data-dir <split> --models label=ckpt [...] [--n 10] [--max-gids 200]
"""
import argparse, os, sys
import numpy as np
import torch as t
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True)
ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--n", type=int, default=10)
ap.add_argument("--max-gids", type=int, default=200)
A = ap.parse_args(); dev = t.device("cuda")
D = C.load(A.data_dir, ["val", "test"], A.max_gids); own, _ = C.donors(D)
N, P = len(D["gid"]), D["Y"].shape[1]; n = A.n
Y = D["Y"][..., :2].numpy(); c = D["SP"][..., :2].numpy().mean(1, keepdims=True)
d = np.linalg.norm(Y - c, axis=-1)
print(f"[ctx_window] {A.data_dir}: {N} transits, {len(set(D['gid']))} deployments, {n} calibration points")
print("  median source distance to the array centroid by point index (m): "
      + "  ".join(f"{k}:{np.median(d[:, k]):.0f}" for k in (0, 10, 20, 30, 40, P - 1)))
rng = np.random.default_rng(0)
wins = [(f"[{a},{a + n})", np.arange(a, a + n)) for a in sorted({min(s, P - n) for s in (0, n, 20, 30, P - n)})]
wins += [("spread over the transit", np.linspace(0, P - 1, n).round().astype(int)),
         ("random subset (fixed)", np.sort(rng.permutation(P)[:n]))]
for spec in A.models:
    lbl, path = spec.split("=", 1)
    b = C.E.load_model(path, dev); model, ym, ys = b["model"], b["ym"], b["ys"]
    geo = getattr(model, "ctx_geometry", False)
    row = []
    for wl, sel in wins:
        loc = np.empty(N)
        with t.no_grad():
            for a in range(0, N, 128):
                idx = np.arange(a, min(a + 128, N)); o = own[idx]
                cx = D["X"][o][:, sel].to(dev); cy = (D["Y"][o][:, sel].to(dev) - ym) / ys
                sp = None if geo else D["SP"][idx].to(dev)
                mean = model(cx, cy, D["X"][idx].to(dev), None, sensor_pos=sp)[0]
                loc[idx] = ((mean * ys + ym)[..., :2] - D["Y"][idx][..., :2].to(dev)).norm(dim=-1).mean(1).cpu().numpy()
        row.append(f"{wl} {loc.mean():.2f}")
    print(f"  {lbl:10s} " + " | ".join(row), flush=True)
    del b
