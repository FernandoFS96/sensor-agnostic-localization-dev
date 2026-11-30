"""B3 failure diagnostic, part 1 (26 Nov 2026, user-approved, CPU): the learned geometry stage's sensor-position
estimates on exactly the finals' transits and donors (eval_calibration.py load_pool + pairs, eval seed 0, cap_traj 6;
context = the donor's first n points, exact labels), for the 5 final B3 seeds and n = 20, 30, 40.
Output: <out>/learned_geo.npz with gid, traj (target), dtraj (donor), pool, and s<seed>_n<n>_G (N, S, 2), _sd (N, S, 2).
Usage: b3_fail_geo.py [--threads 8]
"""
import argparse, glob, os, sys, time
import numpy as np
import torch as t

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "scripts", "eval")); sys.path.insert(0, REPO)
import eval_suite as E  # noqa: E402
from eval_calibration import load_pool, pairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=os.path.join(REPO, "data/calib_10k/hermite_distinct/processed_delay/geometry_split"))
ap.add_argument("--exp", default="B3_small_win_pilot96_warm_r160k_ln5_det")
ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--ns", default="20,30,40")
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--out", default=os.path.join(REPO, "output/eval_paper/context_diag/fail_diag/learned_geo.npz"))
A = ap.parse_args(); t.set_num_threads(A.threads); dev = t.device("cpu"); t0 = time.time()

PR = pairs(load_pool(A.data_dir, 18), 6, 0)
Xd = t.tensor(np.stack([dn["X"] for _, _, dn in PR])); Yd = t.tensor(np.stack([dn["y"] for _, _, dn in PR]))
save = dict(gid=np.array([g for g, _, _ in PR]), traj=np.array([tg["traj"] for _, tg, _ in PR]),
            dtraj=np.array([dn["traj"] for _, _, dn in PR]), pool=np.array([tg["pool"] for _, tg, _ in PR]))
print(f"[b3_fail_geo] {len(PR)} transits, {len(set(save['gid']))} deployments ({time.time() - t0:.0f} s)", flush=True)
for s in (int(z) for z in A.seeds.split(",")):
    path = sorted(glob.glob(os.path.join(REPO, f"output/hydra/training/*/{A.exp}/seed_{s}")))[-1] + "/best.pt"
    b = E.load_model(path, dev); m = b["model"]
    for n in (int(z) for z in A.ns.split(",")):
        G, SD = [], []
        with t.no_grad():
            for a in range(0, len(PR), A.batch):
                cy = (Yd[a:a + A.batch, :n] - b["ym"]) / b["ys"]
                pos, sd = m.estimate_geometry(Xd[a:a + A.batch, :n], cy)
                G.append(pos.numpy()); SD.append(sd.numpy())
        save[f"s{s}_n{n}_G"] = np.concatenate(G); save[f"s{s}_n{n}_sd"] = np.concatenate(SD)
        print(f"  seed {s} n {n} done ({time.time() - t0:.0f} s)", flush=True)
    del b, m
os.makedirs(os.path.dirname(A.out), exist_ok=True); np.savez_compressed(A.out, **save); print(f"saved {A.out}", flush=True)
