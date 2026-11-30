"""Geometry pool for the synthetic calibration pilot (19 November 2026, notes 13.19).
Sensor and source positions only (no records) of every TRAINING transit of B3 (cell g8000_t50:
8000 layouts x 50 transits) and B3-env (cell g16000_t20: 16 000 x 20), and of the VALIDATION
transits of both (test tasks for the pilot). Horizontal coordinates in metres.
Output: output/eval_paper/context_diag/pilot/geom_pool.npz
  train_P (N, 50, 2) source positions, train_G (N, 10, 2) sensor positions, train_src (N,) 0 = B3, 1 = B3-env
  val_P, val_G, val_src, val_gid likewise
"""
import os, pickle
import numpy as np
SRC = {"train": [("data/calib_10k/cells/g8000_t50/train_data.pkl", 0), ("data/calib_env/cells/g16000_t20/train_data.pkl", 1)],
       "val": [("data/calib_10k/hermite_distinct/processed_delay/geometry_split/val_data.pkl", 0),
               ("data/calib_env/hermite_distinct/processed_delay/geometry_split/val_data.pkl", 1)]}
out = {}
for pool, items in SRC.items():
    P, G, src, gid = [], [], [], []
    for f, k in items:
        S = pickle.load(open(f, "rb"))
        P.append(np.stack([np.asarray(s["y"], np.float32)[:, :2] for s in S]))
        G.append(np.stack([np.asarray(s["sensor_pos"], np.float32)[:, :2] for s in S]))
        src.append(np.full(len(S), k, np.int8)); gid.append(np.array([int(s["geometry_id"]) for s in S]))
        print(f"{pool}: {f}: {len(S):,} transits, {len(set(gid[-1].tolist()))} deployments", flush=True)
        del S
    out.update({f"{pool}_P": np.concatenate(P), f"{pool}_G": np.concatenate(G), f"{pool}_src": np.concatenate(src),
                f"{pool}_gid": np.concatenate(gid)})
os.makedirs("output/eval_paper/context_diag/pilot", exist_ok=True)
np.savez("output/eval_paper/context_diag/pilot/geom_pool.npz", **out)
print({k: v.shape for k, v in out.items()})
