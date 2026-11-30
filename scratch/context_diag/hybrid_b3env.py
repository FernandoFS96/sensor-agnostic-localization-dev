"""Hybrid check on B3-env (19 November 2026, notes 13.19): our localizers fed the CLASSICAL sensor
estimates (fully classical calibration, positions and environment fitted, saved by
geo_classical_env.py --save) instead of the true positions. Same 400 held-out deployments, same donor
transits and the same first n calibration points as the classical run (ctx_controls.load / donors).
The model reads only x, y of the sensors (ctxreg uses sensor_pos[..., :2]).
Usage: hybrid_b3env.py --models label=ckpt ... [--ns 30 40]
"""
import argparse, os, sys
import numpy as np
import torch as t
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data/calib_env/hermite_distinct/processed_delay/geometry_split")
ap.add_argument("--saved", default="output/eval_paper/context_diag/pilot/b3env_classical_full_n{n}.npz")
ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--ns", type=int, nargs="+", default=[30, 40])
A = ap.parse_args(); dev = t.device("cuda")
D = C.load(A.data_dir, ["val", "test"], 200); own, _ = C.donors(D)
N = len(D["gid"]); X, Y, SPt = D["X"].to(dev), D["Y"].to(dev), D["SP"].to(dev)


@t.no_grad()
def localize(b, n, SP, batch=64):
    ym, ys = b["ym"], b["ys"]; out = np.empty(N)
    for a in range(0, N, batch):
        idx = t.arange(a, min(a + batch, N), device=dev); o = t.as_tensor(own[idx.cpu().numpy()], device=dev)
        cy = Y[o, :n]; cy = (cy - ym) / ys if ym is not None else cy
        mean = b["model"](X[o, :n], cy, X[idx], None, sensor_pos=SP[idx])[0]
        mean = mean * ys + ym if ym is not None else mean
        out[a:a + len(idx)] = (mean[..., :2] - Y[idx][..., :2]).norm(dim=-1).mean(1).cpu().numpy()
    return out


models = {}
for spec in A.models:
    lbl, path = spec.split("=", 1); models[lbl] = C.E.load_model(path, dev); models[lbl]["model"].eval()
print(f"[hybrid_b3env] {N} transits, {len(set(D['gid']))} deployments; models {list(models)}", flush=True)
for lbl, b in models.items():
    for n in A.ns:
        loc = localize(b, n, SPt)
        print(f"  {lbl:10s} n={n}: true positions               localization MAE {loc.mean():6.2f} median transit {np.median(loc):5.2f}", flush=True)
for n in A.ns:
    Z = np.load(A.saved.format(n=n))
    assert (Z["gid"] == D["gid"]).all() and (Z["own"] == own).all(), "classical run used other transits or donors"
    SP = SPt.clone(); SP[..., :2] = t.as_tensor(Z[f"full_n{n}_G"], dtype=SP.dtype, device=dev)
    e = (SP[..., :2] - SPt[..., :2]).norm(dim=-1).cpu().numpy()
    print(f" n = {n}: classical sensor estimates, error median {np.median(e):.2f} m, p90 {np.percentile(e, 90):.2f} m", flush=True)
    for lbl, b in models.items():
        loc = localize(b, n, SP)
        print(f"  {lbl:10s} n={n}: CLASSICAL sensor estimates  localization MAE {loc.mean():6.2f} median transit {np.median(loc):5.2f}", flush=True)
