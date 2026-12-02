"""Summary of the AOR input-side controls on the follow-up's finals (29 Nov 2026; queue_aor_controls.sh).

Per benchmark (output/eval_paper/context_diag/aorc_<bench>/per_transit.npz, eval seed 0) and model: intact MAE, then
the error ratio (control MAE / intact MAE on the same transits) for
  noise      target acoustics replaced by Gaussian noise of the same overall sd
  zero       target acoustics set to zero
  order_tgt  target points fed in a random order (context in its order)
  order      context and target points in a random order (the AOR order control)
and the no-acoustics reference (every target at the mean calibration position), in m. Ratios: per training seed,
then mean (sd over seeds); the order ratios also as the ratio of medians, since a few transits can carry them.
Reading (AOR paper, Section 4): a ratio near 1 means the input is not used, above 1 that it is. In the calibration
protocol the context is another transit, so order_tgt is the test for a trajectory shortcut on the target track;
order also breaks the calibration track's time order, which is real information (B3 / B3-env orient their
canonical frame from its first to its last point). B1: theta 0.1 only (the trained half).
Usage: aor_controls_summary.py [bench ...]
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
O = os.path.join(REPO, "output/eval_paper/context_diag")
NAMES = {"b2": "tone B2", "b12": "tone B1+B2", "b1": "tone B1 (theta 0.1)", "b2c": "chirp B2", "b3": "B3 (30 pts)",
         "b3e": "B3-env (30 pts)", "b3m": "B3 two-candidate add-on (30 pts)", "b3em": "B3-env two-candidate add-on (30 pts)",
         "b3em5": "B3-env two-candidate, seeds 0-3 + 5 (30 pts)"}
CTRL = ("noise", "zero", "order_tgt", "order")
benches = sys.argv[1:] or list(NAMES)
for bn in benches:
    f = os.path.join(O, f"aorc_{bn}", "per_transit.npz")
    if not os.path.exists(f):
        continue
    Z = dict(np.load(f))
    if bn == "b1":
        k = np.isclose(Z["theta"], 0.1); Z = {a: (v[k] if np.ndim(v) else v) for a, v in Z.items()}
    print(f"\n== {NAMES[bn]}: {len(np.unique(Z['gid']))} deployments, {int(Z['n_ctx'])} calibration points, eval seed 0")
    print(f"  {'model':8s} {'seeds':>5s} {'MAE':>7s} " + " ".join(f"{c + ' x':>16s}" for c in CTRL)
          + f" {'order x (medians)':>18s} {'no-acoustics ref':>17s}")
    for m in dict.fromkeys(Z["model"]):
        k = Z["model"] == m; seeds = np.unique(Z["train_seed"][k])
        mae = [Z["mae"][k & (Z["train_seed"] == s)].mean() for s in seeds]
        cells = []
        for c in CTRL:
            r = [Z[f"mae_{c}"][k & (Z["train_seed"] == s)].mean() / Z["mae"][k & (Z["train_seed"] == s)].mean() for s in seeds]
            cells.append(f"{np.mean(r):8.2f} ({np.std(r, ddof=1) if len(r) > 1 else 0:5.2f})")
        med = np.mean([np.median(Z["mae_order"][k & (Z["train_seed"] == s)]) / np.median(Z["mae"][k & (Z["train_seed"] == s)])
                       for s in seeds])
        print(f"  {m:8s} {len(seeds):5d} {np.mean(mae):7.2f} " + " ".join(f"{c:>16s}" for c in cells)
              + f" {med:18.2f} {Z['mae_const'][k].mean():17.2f}")
