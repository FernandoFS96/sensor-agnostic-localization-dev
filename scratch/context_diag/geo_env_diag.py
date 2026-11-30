"""Does the B3-env geometry stage infer the sound speed? (22 Nov 2026, notes 13.29; evaluation only, CPU.)

The peak ranges are s * slant distance with s = 1500 / c (c the deployment's true sound speed). A stage that
ignores c places each sensor about s times as far from the calibration points as the truth, so its radial error
(the component of the sensor's error along the direction from the context points' centroid to the true sensor;
positive = estimated too far) is about (s - 1) * d, d the true sensor's distance from that centroid. Regressing the
learned radial error on (s - 1) * d gives a slope near 1 if the stage ignores c and near 0 if it corrects it.
Also: median translation error (common offset of the array) and sensor error per quintile of |c - 1500| and of dz.
Same transits and donors as geo_eval.py / geo_window_diag.py.
Models with the environment head (spatial.geo_env_weight > 0, 22 Nov 2026): also the head's own median |c error|
and |dz error| (the classical fit's c error is about 1 m/s at 40 points).
Usage: geo_env_diag.py --data-dir <B3-env split> --raw <hermite_distinct> --models label=ckpt [...] [--windows 0:40,0:50]
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import torch as t
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import ctx_controls as C  # noqa: E402
from geo_window_diag import estimate  # noqa: E402


@t.no_grad()
def estimate_env(b, D, own, a0, n, dev, batch=256):
    """The environment head's (s, dz) per transit, (N, 2), from the same donor windows as estimate()."""
    model, ym, ys = b["model"], b["ym"], b["ys"]
    N = len(D["gid"]); out = np.empty((N, 2), np.float32)
    for a in range(0, N, batch):
        idx = np.arange(a, min(a + batch, N)); o = own[idx]
        w = a0 + np.arange(n)[None]
        e, _ = model.estimate_environment(D["X"][o[:, None], w].to(dev), (D["Y"][o[:, None], w].to(dev) - ym) / ys)
        out[idx] = e.cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--raw", required=True)
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--pools", default="val,test")
    ap.add_argument("--max-gids", type=int, default=200); ap.add_argument("--windows", default="0:40,0:50")
    ap.add_argument("--threads", type=int, default=16)
    A = ap.parse_args()
    t.set_num_threads(A.threads); dev = t.device("cpu")
    D = C.load(A.data_dir, A.pools.split(","), A.max_gids)
    own, _ = C.donors(D); keep = own >= 0; own = np.where(keep, own, 0)
    envs = {}
    for f in sorted(glob.glob(os.path.join(A.raw, "_manifest_*.pkl"))):
        envs.update(pickle.load(open(f, "rb"))["environments"])
    gid = np.asarray(D["gid"])
    c = np.array([envs[int(g)]["c"] for g in gid]); dz = np.array([envs[int(g)]["h0"] - envs[int(g)]["hr0"] for g in gid])
    s = 1500.0 / c
    SP = D["SP"][..., :2].numpy(); Y = D["Y"][..., :2].numpy()
    print(f"[geo_env_diag] {keep.sum()} transits, {len(set(gid[keep].tolist()))} deployments; c {c.min():.0f}-{c.max():.0f} "
          f"m/s (|c - 1500| median {np.median(np.abs(c - 1500)):.1f}), dz {dz.min():.0f}-{dz.max():.0f} m", flush=True)
    qc = np.quantile(np.abs(c - 1500)[keep], [0.2, 0.4, 0.6, 0.8]); qd = np.quantile(dz[keep], [0.2, 0.4, 0.6, 0.8])
    for spec in A.models:
        lbl, path = spec.split("=", 1)
        b = C.E.load_model(path, dev)
        for w in A.windows.split(","):
            a0, a1 = (int(z) for z in w.split(":"))
            pos, _ = estimate(b, D, own, a0, a1 - a0, dev)
            cen = Y[own][:, a0:a1].mean(1)                                     # (N, 2) context centroid
            d = pos - SP
            u = SP - cen[:, None]; dist = np.linalg.norm(u, axis=-1); u = u / dist[..., None]
            radial = (d * u).sum(-1)                                           # (N, S) + = estimated too far
            x = ((s[:, None] - 1) * dist)[keep].ravel(); yv = radial[keep].ravel()
            slope = (x * (yv - yv.mean())).sum() / ((x - x.mean()) ** 2).sum()
            r2 = np.corrcoef(x, yv)[0, 1] ** 2
            off = d.mean(1); trans = np.linalg.norm(off, axis=-1)
            err = np.linalg.norm(d, axis=-1).mean(1)
            rho_c = spearmanr(np.abs(c - 1500)[keep], trans[keep]).correlation
            rho_d = spearmanr(dz[keep], trans[keep]).correlation
            # residual radial error after removing the c-scale part with the fitted slope
            res = (radial - slope * (s[:, None] - 1) * dist)[keep]
            print(f"  {lbl:5s} [{a0},{a1}): radial error vs (s - 1) * distance: slope {slope:5.2f} (1 = ignores c, "
                  f"0 = corrects it), R^2 {r2:.2f}; radial error median |.| {np.median(np.abs(radial[keep])):5.2f} m, "
                  f"after removing the c part {np.median(np.abs(res)):5.2f} m; Spearman(translation, |c - 1500|) "
                  f"{rho_c:+.2f}, (translation, dz) {rho_d:+.2f}", flush=True)
            if getattr(b["model"].geometry, "env", None) is not None:
                e = estimate_env(b, D, own, a0, a1 - a0, dev)
                print(f"      environment head: |c error| median {np.median(np.abs(1500.0 / e[:, 0] - c)[keep]):5.2f} "
                      f"m/s, |dz error| median {np.median(np.abs(e[:, 1] - dz)[keep]):5.2f} m", flush=True)
            bc = np.digitize(np.abs(c - 1500), qc); bd = np.digitize(dz, qd)
            for name, bins, edges in (("|c - 1500|", bc, qc), ("dz", bd, qd)):
                row = []
                for k in range(5):
                    m = keep & (bins == k)
                    row.append(f"{np.median(trans[m]):5.2f}/{np.median(err[m]):5.2f}")
                print(f"      by {name:10s} quintile (edges {', '.join(f'{e:.1f}' for e in edges)}): "
                      f"translation / per-transit mean sensor error, medians {' | '.join(row)}", flush=True)
        del b


if __name__ == "__main__":
    main()
