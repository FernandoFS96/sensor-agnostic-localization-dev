"""Render the follow-up figures from the final comparison tables and B3 diagnostics."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, GRAY = "#246CA3", "#AE502B", "#20816E", "#68737C"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "axes.labelcolor": "#263641",
                     "axes.titlelocation": "left", "axes.titlesize": 10})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def bars(ax, groups, series, colors, labels):
    x = np.arange(len(groups))
    width = 0.72 / len(series)
    for i, values in enumerate(series):
        ix = np.flatnonzero(np.isfinite(values))
        rect = ax.bar(x[ix] + width * (i - (len(series) - 1) / 2), np.asarray(values)[ix],
                      width * .92, color=colors[i], label=labels[i])
        ax.bar_label(rect, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, groups)
    ax.set_ylabel("Mean position error (m)")
    ax.grid(axis="y", alpha=.22)


# Front-end factorial in notes/followup_status.md §3.3 and 25 November Fourier checks.
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), width_ratios=[.88, 1.25], layout="constrained")
bars(axes[0], ["B1", "B2"], [[18.57, 19.23], [1.83, 1.30]], [GRAY, BLUE],
     ["Earlier PFN", "Refined PFN"])
bars(axes[1], ["Legacy", "Intermediate", "Refined"], [[23.16, 12.75, 3.92], [13.28, 7.78, 3.01]],
     [GRAY, GREEN], ["Original frame", "Centroid frame"])
for ax, title in zip(axes, ["(a) Complete localizers", "(b) B1, no calibration context"]):
    ax.set_ylim(0, 29)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
save(fig, "front_end")

# budget_merge_b2.log, budget_merge_b12.log and fin_b1_intervals.log.
fig, ax = plt.subplots(figsize=(6.5, 2.6), layout="constrained")
bars(ax, ["B1\nfixed environment", "B2\nfixed layout", "B1+B2\nboth vary"],
     [[1.85, 3.82, 6.14], [1.83, 1.54, 2.59], [np.nan, 1.31, 2.50]],
     [GRAY, BLUE, GREEN], ["No-context regressor", "PFN, 10 fixes", "True environment"])
ax.set_ylim(0, 7)
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
save(fig, "context")

# Fixed budgets and matched-cost extensions, final five localizer fits.
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.35), sharey=True)
fig.subplots_adjust(left=.095, right=.985, bottom=.32, top=.90, wspace=.12)
budgets = [20, 30, 40, 50]
panels = [
    ("(a) B3", [8.94, 3.24, 2.97, 2.92], [27.55, 5.86, 3.48, 3.05],
     [18.18, 4.67, 3.49, 3.21], 31.1, [2.99, 3.83]),
    ("(b) B3-env", [12.86, 4.89, 4.04, 3.83], [23.57, 6.50, 4.39, 3.93],
     [25.43, 6.56, 4.29, 3.69], 32.4, [4.10, 4.87]),
]
for ax, (title, two, one, ls, mean_fixes, adaptive) in zip(axes, panels):
    ax.plot(budgets, two, color=BLUE, marker="o", ms=4, label="Two candidates")
    ax.plot(budgets, one, color=GRAY, marker="^", ms=4, ls="--", label="One candidate")
    ax.plot(budgets, ls, color=ORANGE, marker="s", ms=4, label="Least squares")
    for error, color in zip(adaptive, [BLUE, ORANGE]):
        ax.scatter(mean_fixes, error, color=color, marker="D", s=38,
                   edgecolor="white", linewidth=.7, zorder=3)
    ax.set(title=title, xlabel="Calibration fixes", xticks=budgets, yscale="log", ylim=(2.5, 34))
    ax.set_yticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
    ax.minorticks_off()
    ax.grid(axis="y", alpha=.22)
axes[0].set_ylabel("Mean position error (m)")
handles, _ = axes[0].get_legend_handles_labels()
handles.append(Line2D([], [], color=GRAY, ls="", marker="D", label="Adaptive budget"))
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
save(fig, "geometry")

# Worked example. Median error among seed-0 failures on straightest-quintile test tracks.
fd = ROOT / "output/eval_paper/context_diag/fail_diag"
with np.load(fd / "diag_n30.npz") as z, np.load(fd / "learned_geo.npz") as g:
    assert np.array_equal(z["gid"], g["gid"]) and np.array_equal(z["traj"], g["traj"])
    errors = z["Lm"][0]
    cases = np.flatnonzero((z["pool"] == "test") & (errors > 20) &
                           (z["straight"] < np.quantile(z["straight"], .2)))
    i = cases[np.argsort(errors[cases])[len(cases) // 2]]
    gid, donor = int(g["gid"][i]), int(g["dtraj"][i])
    p = ROOT / f"data/calib_10k/hermite_distinct/position_set_{gid:02d}/channel_option_0.1/random"
    track = np.load(p / "trajectory/trajectories.npy")[:2, donor, :30].T
    true = np.load(p / "channel_info/sensor_positions_0.1.npy")[:2].T
    estimate = g["s0_n30_G"][i]
    assert np.allclose(np.linalg.norm(true-estimate, axis=1), z["eL"][0, i], atol=.001)
    origin = track.mean(0)
    _, _, frame = np.linalg.svd(track-origin, full_matrices=False)
    frame[0] *= np.sign((track[-1]-track[0]) @ frame[0])
    frame[1] *= np.sign((true[2]-origin) @ frame[1])
    track, truth, estimate = [(a-origin) @ frame.T for a in [track, true, estimate]]
fig, ax = plt.subplots(figsize=(6.4, 2.8), layout="constrained")
ax.axhline(0, color=GRAY, ls="--", lw=.8)
ax.plot(*track.T, ".-", color=BLUE, lw=1, ms=3, label="Calibration fixes")
j = 2
ax.plot([truth[j, 0]]*2, [-truth[j, 1], truth[j, 1]], color=GRAY, lw=1, ls=":")
ax.scatter(*truth[j], color=GREEN, marker="^", s=44, label="True receiver")
ax.scatter(truth[j, 0], -truth[j, 1], edgecolor=GREEN, facecolor="none", marker="v", s=44, label="Reflected position")
ax.scatter(*estimate[j], color=ORANGE, marker="x", s=48, label="Estimated receiver")
ax.set(xlabel="Along the calibration track (m)", ylabel="Cross-track (m)", aspect="equal")
ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7)
ax.margins(x=.09, y=.14)
save(fig, "reflection")

# Appendix D uses the same donor, target and calibration-axis frame as the receiver example.
with np.load(OUT / "source_track_data.npz") as case:
    assert (int(case["deployment"]), int(case["donor_id"]), int(case["target_id"])) == (gid, donor, 5)
    np.testing.assert_allclose((case["calibration"] - origin) @ frame.T, track, atol=1e-4)
    target = (case["truth"] - origin) @ frame.T
    estimates = [(case[key] - origin) @ frame.T for key in ("single", "two", "ls")]

fig, axes = plt.subplots(3, 1, figsize=(6.1, 6.35), sharex=True, sharey=True)
fig.subplots_adjust(left=.16, right=.97, top=.94, bottom=.13, hspace=.30)
titles = ["(a) Single-candidate PFN", "(b) Two-candidate PFN", "(c) Peak-range LS"]
for ax, title, predicted in zip(axes, titles, estimates):
    ax.plot(*track.T, ls="--", marker=".", lw=.9, ms=2.2, color=GRAY, label="Calibration fixes")
    ax.plot(*target.T, color="#242B33", lw=1.6, label="True source track")
    # Selected correspondences help show displacement along a curved track.
    for j in range(0, len(target), 5):
        ax.plot([target[j, 0], predicted[j, 0]], [target[j, 1], predicted[j, 1]],
                color=ORANGE, lw=.65, alpha=.5, zorder=1)
    ax.scatter(*predicted.T, color=ORANGE, s=12, edgecolors="white", linewidths=.24,
               label="Estimated positions", zorder=3)
    mae = np.linalg.norm(predicted - target, axis=1).mean()
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_title(f"Transit MAE  {mae:.1f} m", fontsize=8, loc="right", color="#45515C")
    ax.set_aspect("equal", adjustable="box")
    ax.set_yticks([-200, -100, 0])
    ax.grid(alpha=.14)
axes[-1].set_xlabel("Along the calibration track (m)")
axes[1].set_ylabel("Cross-track (m)")
handles, labels = axes[-1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
save(fig, "source_track")
