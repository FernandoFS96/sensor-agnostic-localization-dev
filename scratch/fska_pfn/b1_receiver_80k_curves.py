"""Learning curves of the B1 receiver-attention follow-up (notes/fska_pfn/receiver_b1_80k.md, 10 Dec 2026).

The trainer logs, every --log-every updates, the MAE (points 11-50, mean over points) of the FIRST 1,000
validation transits. The 80k arms log every 2,500 updates (run_*.json "log"); the 40k pilot arms logged every
5,000 updates (text logs). The subset and the metric are the same for all runs, so the curves are comparable
with each other; they are not the full-validation, deployment-averaged scores of the note's tables. The
reference line is the archived 80k standard softmax scored on the same 1,000 transits.

Checks: the last logged value of every run equals its final checkpoint's per-transit errors on the same subset.

    python scratch/fska_pfn/b1_receiver_80k_curves.py
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402
import numpy as np                                                           # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
V1 = os.path.join(ROOT, "output/fska_pfn/b1_receiver_v1")
V80 = os.path.join(ROOT, "output/fska_pfn/b1_receiver_80k")
# reference palette, slots 1-3 (validated all-pairs, light mode); text and axes in text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def pilot_curve(name):
    pat = re.compile(r"step (\d+): train [\d.]+ m, held-out \(1000 transits\) ([\d.]+) m")
    pts = [(int(m.group(1)), float(m.group(2))) for m in pat.finditer(open(os.path.join(V1, "logs", f"train_{name}.log")).read())]
    return np.array(pts)


def run_curve(tag):
    log = json.load(open(os.path.join(V80, "runs", f"run_{tag}.json")))["log"]
    return np.array([(r["step"], r["heldout_1000_m"]) for r in log])


def subset_mae(path):
    return float(np.load(path)["point_err_m"][:1000, 10:].mean())


def main():
    series = [  # key, label, colour, dashed, curve, per-transit file
        ("A80", "A  simplified FSKA, 80k", BLUE, False, run_curve("acoustic_raw_b1rx80k_fska_fixed"),
         os.path.join(V80, "runs", "per_transit_acoustic_raw_b1rx80k_fska_fixed.npz")),
        ("B80", "B  simplified softmax, 80k", ORANGE, False, run_curve("acoustic_raw_b1rx80k_softmax_fixed"),
         os.path.join(V80, "runs", "per_transit_acoustic_raw_b1rx80k_softmax_fixed.npz")),
        ("C80", "C  softmax, FFN 857, 80k", AQUA, False, run_curve("acoustic_raw_b1rx80k_softmax_learned_ffn857"),
         os.path.join(V80, "runs", "per_transit_acoustic_raw_b1rx80k_softmax_learned_ffn857.npz")),
        ("A40", "A  simplified FSKA, 40k pilot", BLUE, True, pilot_curve("fska_fixed"),
         os.path.join(V1, "runs", "per_transit_acoustic_raw_b1rx_fska_fixed.npz")),
        ("B40", "B  simplified softmax, 40k pilot", ORANGE, True, pilot_curve("softmax_fixed"),
         os.path.join(V1, "runs", "per_transit_acoustic_raw_b1rx_softmax_fixed.npz")),
    ]
    rows = []
    for key, label, _, _, c, f in series:
        final = subset_mae(f)
        if abs(final - c[-1, 1]) > 0.006:                 # logged with 2 decimals in the pilot text logs
            raise SystemExit(f"{key}: last logged {c[-1, 1]:.3f} m vs final checkpoint {final:.3f} m on the subset")
        rows.append({"run": key, "label": label, "steps": c[:, 0].astype(int).tolist(), "mae_m": c[:, 1].tolist(),
                     "final_checkpoint_subset_m": final})
    ref = np.load(os.path.join(V80, "analysis", "reference_S80.npz"))["point_err_m"][:1000, 10:].mean()

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    for key, label, col, dashed, c, _ in series:
        ax.plot(c[:, 0] / 1000, c[:, 1], color=col, lw=1.6 if dashed else 2.0, ls=(0, (4, 2.5)) if dashed else "-",
                label=label, solid_capstyle="round", zorder=3 if not dashed else 2)
    ax.hlines(ref, 0, 80, color=TEXT2, lw=1.2, ls=":", zorder=1)          # stops at 80k: clear of the end labels
    ax.text(1.0, ref - 0.12, f"archived standard softmax (FFN 1024), 80k: {ref:.2f} m", color=TEXT2, fontsize=8,
            va="top", ha="left")
    for key, label, col, dashed, c, _ in series:          # direct labels at the 80k ends only
        if not dashed:
            ax.annotate(f"{key[0]} {c[-1, 1]:.2f}", (c[-1, 0] / 1000, c[-1, 1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, 88)
    ax.set_ylim(2.5, 10)
    ax.set_xticks(range(0, 81, 10))
    ax.set_xlabel("updates (thousands)", color=TEXT, fontsize=9)
    ax.set_ylabel("MAE, first 1,000 validation transits [m]", color=TEXT, fontsize=9)
    ax.set_title("Held-out MAE during training (seed 0; curves above 10 m are clipped)", color=TEXT, fontsize=10,
                 loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    leg = ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=TEXT)
    fig.tight_layout()
    out = os.path.join(V80, "analysis", "learning_curves")
    fig.savefig(out + ".png")
    fig.savefig(out + ".pdf")
    json.dump({"reference_S80_first1000_m": float(ref), "runs": rows}, open(out + ".json", "w"), indent=1)
    print(f"wrote {out}.png/.pdf/.json; reference {ref:.3f} m")
    for r in rows:
        print(f"  {r['run']}: last logged {r['mae_m'][-1]:.3f} m, final checkpoint on subset {r['final_checkpoint_subset_m']:.3f} m")


if __name__ == "__main__":
    main()
