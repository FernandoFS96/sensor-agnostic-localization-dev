"""Errors-in-variables least squares on the label-noise pilot's synthetic test tasks (20 Nov 2026, notes 13.22):
classical_lm.calibrate_eiv started from the stored least-squares solution (pilot_tasks.py --label-noise),
the GPS sd known, compared with plain least squares and the learned estimators on the SAME tasks
(est_fresh_ln{sd}_errors.npz: trained with that noise; est_fresh_on_noisy_errors.npz: trained clean).
Sensor-position error median / mean / p90, plus the paired share of sensors where EIV beats the learned one.
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classical_lm import calibrate_eiv  # noqa: E402
O = "output/eval_paper/context_diag/pilot"
st3 = lambda e: f"{np.median(e):6.2f} / {e.mean():6.2f} / {np.percentile(e, 90):6.2f}"
save = {}
for st in ("b3env", "b3"):
    for sd in (2, 5):
        T = np.load(f"{O}/test_tasks_{st}_ln{sd}.npz"); Ltr = np.load(f"{O}/est_fresh_ln{sd}_errors.npz"); Lcl = np.load(f"{O}/est_fresh_on_noisy_errors.npz")
        for n in (20, 30, 40):
            t0 = time.time(); P, R, G = T["P_obs"][:, :n], T["peak"][:, :n], T["G"]
            s, dz, Ge, Q = calibrate_eiv(P, R, sd, T[f"ls_s_n{n}"], T[f"ls_dz_n{n}"], T[f"ls_G_n{n}"])
            e_ls = np.linalg.norm(T[f"ls_G_n{n}"] - G, axis=-1); e_eiv = np.linalg.norm(Ge - G, axis=-1)
            e_lt = Ltr[f"{st}_ln{sd}_n{n}"]; e_lc = Lcl[f"{st}_ln{sd}_n{n}"]
            save[f"{st}_ln{sd}_n{n}_eiv_G"] = Ge; save[f"{st}_ln{sd}_n{n}_eiv_err"] = e_eiv
            print(f"{st:5s} GPS {sd} m, n={n}: sensor error median / mean / p90 | LS {st3(e_ls)} | EIV {st3(e_eiv)} | "
                  f"learned (noise-trained) {st3(e_lt)} | learned (clean-trained) {st3(e_lc)} | EIV better on {np.mean(e_eiv < e_lt):.0%} of sensors  ({time.time() - t0:.0f} s)", flush=True)
np.savez_compressed(f"{O}/eiv_pilot.npz", **save); print("saved", flush=True)
