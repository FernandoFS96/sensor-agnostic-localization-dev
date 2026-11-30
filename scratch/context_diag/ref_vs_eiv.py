"""Learned estimator with refinement vs errors-in-variables on the 5 m label-noise synthetic tasks (20 Nov 2026,
notes 13.27). Same tasks for all: plain LS (test_tasks_*_ln5.npz), EIV (eiv_pilot.npz), the single-pass learned
estimator trained with 5 m noise (est_fresh_ln5_errors.npz) and the one-pass refinement (est_fresh_ln5_ref1_errors.npz).
Sensor-position error median / mean / p90 [m] and the paired share of sensors where EIV is closer.
Usage: ref_vs_eiv.py [tag of the refined run, default fresh_ln5_ref1]
"""
import sys
import numpy as np

O = "output/eval_paper/context_diag/pilot"
tag = sys.argv[1] if len(sys.argv) > 1 else "fresh_ln5_ref1"
E = np.load(f"{O}/eiv_pilot.npz"); L1 = np.load(f"{O}/est_fresh_ln5_errors.npz"); LR = np.load(f"{O}/est_{tag}_errors.npz")
st3 = lambda e: f"{np.median(e):6.2f} / {e.mean():6.2f} / {np.percentile(e, 90):6.2f}"
for st in ("b3env", "b3"):
    T = np.load(f"{O}/test_tasks_{st}_ln5.npz")
    for n in (20, 30, 40):
        k = f"{st}_ln5_n{n}"
        e_ls = np.linalg.norm(T[f"ls_G_n{n}"] - T["G"], axis=-1).ravel()
        e_eiv = E[f"{k}_eiv_err"].ravel(); e1 = L1[k].ravel(); er = LR[k].ravel()
        assert e_ls.shape == e_eiv.shape == e1.shape == er.shape
        print(f"{st:5s} GPS 5 m, n={n}: median / mean / p90 | LS {st3(e_ls)} | EIV {st3(e_eiv)} | learned single pass "
              f"{st3(e1)} | learned + refinement {st3(er)} | EIV closer on {np.mean(e_eiv < er):.0%} of sensors "
              f"(single pass {np.mean(e_eiv < e1):.0%})", flush=True)
