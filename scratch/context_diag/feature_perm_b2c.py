"""Which target features carry the chirp B2 model's advantage over the ranging floor? (24 Nov 2026, notes 13.30,
open issue 5). Evaluation only.

The final chirp B2 models get 1.19 m (1.11 as an ensemble) against a classical floor of 1.39 m with the true
positions and environment on the range features alone (floor_check_b2c.py: adding the first-arrival range or a
position prior does not lower it). The records hold four delay features per sensor (data/process_data.py
--delay-features): 0 first-arrival range, 1 peak range, 2 log peak amplitude, 3 delay spread (tau-major layout:
column f * S + s). Here one feature (or a group) of the TARGET points is shuffled across the 50 points of the same
transit, with one permutation per transit shared by all sensors: the feature keeps its values and its consistency
across sensors but no longer belongs to the point it describes. The calibration context is left intact (it
supplies the environment). Same transits and donors as eval_calibration.py (eval seed 0, cap_traj 6, 10 points).
A large loss when a feature is shuffled = the model reads position information from it.
Usage: feature_perm_b2c.py --models label=ckpt [...] [--data-dir <chirp B2 split>]
"""
import argparse, os, sys, time
import numpy as np
import torch as t
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "eval"))
import eval_suite as E  # noqa: E402
from eval_calibration import load_pool, pairs, predict  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data/pathD_chirp/hermite_distinct/processed_delay/geometry_split")
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--n-ctx", type=int, default=10); ap.add_argument("--eval-seed", type=int, default=0)
ap.add_argument("--cap-traj", type=int, default=6); ap.add_argument("--batch", type=int, default=64)
A = ap.parse_args(); t0 = time.time()
dev = t.device("cuda" if t.cuda.is_available() else "cpu")
NAMES = ["first-arrival range", "peak range", "log peak amplitude", "delay spread"]
CONDS = [("intact", []), ("first-arrival range", [0]), ("peak range", [1]), ("log peak amplitude", [2]),
         ("delay spread", [3]), ("both ranges", [0, 1]), ("amplitude + spread", [2, 3]), ("all four", [0, 1, 2, 3])]
by_gid = load_pool(A.data_dir, max(15, A.cap_traj * 3))
pr = pairs(by_gid, A.cap_traj, A.eval_seed)
print(f"[feature_perm_b2c] {len(pr)} transits, {len(by_gid)} deployments, {A.n_ctx} calibration points; target features "
      f"shuffled within each transit (one permutation per transit, shared by the sensors)", flush=True)
models = []
for spec in A.models:
    lbl, path = spec.split("=", 1); models.append((lbl, E.load_model(path, dev)))
F = pr[0][1]["X"].shape[-1]; S = pr[0][1]["sp"].shape[0]; TAU = F // S
assert TAU == 4, f"expected the 4 chirp delay features per sensor, got {TAU}"
res = {lbl: {c: [] for c, _ in CONDS} for lbl, _ in models}
for k in range(0, len(pr), A.batch):
    chunk = pr[k:k + A.batch]
    Xt = t.tensor(np.stack([c[1]["X"] for c in chunk]), device=dev)
    yt = t.tensor(np.stack([c[1]["y"] for c in chunk]), device=dev)
    Xd = t.tensor(np.stack([c[2]["X"] for c in chunk]), device=dev)
    yd = t.tensor(np.stack([c[2]["y"] for c in chunk]), device=dev)
    sp = t.tensor(np.stack([c[1]["sp"] for c in chunk]), device=dev)
    B, P, _ = Xt.shape
    g = t.Generator().manual_seed(1000 * A.eval_seed + k)
    perm = t.stack([t.randperm(P, generator=g) for _ in range(B)]).to(dev)          # (B, P), one per transit
    Xp = Xt[t.arange(B, device=dev)[:, None], perm]                                   # every feature shuffled
    for cond, feats in CONDS:
        Xc = Xt.clone()
        for f in feats:                                                               # tau-major columns f * S + s
            Xc[..., f * S:(f + 1) * S] = Xp[..., f * S:(f + 1) * S]
        for lbl, b in models:
            mu, _ = predict(b, Xc, Xd, yd, sp, A.n_ctx)
            res[lbl][cond] += (mu - yt).norm(dim=-1).mean(1).tolist()
print("MAE [m] over all 50 points (mean over transits); in brackets the ratio to the intact records", flush=True)
for lbl, _ in models:
    base = np.mean(res[lbl]["intact"])
    row = " | ".join(f"{c} {np.mean(v):6.2f} (x{np.mean(v) / base:4.2f})" for c, v in res[lbl].items())
    print(f"  {lbl:8s} {row}", flush=True)
print(f"[feature_perm_b2c] done in {time.time() - t0:.0f} s", flush=True)
