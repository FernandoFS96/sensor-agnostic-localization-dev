"""Dark-theme figures for the AOR paper talk (16:9 Beamer slides).

    python paper/scripts/make_slide_figures.py
    SLIDES_OUT=path/to/figures python paper/scripts/make_slide_figures.py

Every figure is drawn at the size it takes on a 16 x 9 cm Beamer slide, so it
must be included at its natural size (\\includegraphics without width or
scale); the fonts are then 9-10 pt, matching the slide text. Each figure is
written as PDF (for Beamer) and PNG at 300 dpi (for previews or other tools).
FULL figures are 14.0 cm wide, the width of the slide text block.
The background is the slide background, #0E1117.

Reads the same evaluation results as make_figures.py / make_tables.py
(output/eval_paper) and the raw B1 and development-set deployments.
"""
import csv, glob, json, math, os, re, statistics as st
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.spatial import ConvexHull

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EV   = os.path.join(REPO, os.environ.get("EVAL_ROOT", os.path.join("output", "eval_paper")))
OUT  = os.environ.get("SLIDES_OUT", os.path.join(REPO, "presentation_aor", "figures"))
os.chdir(REPO)
os.makedirs(OUT, exist_ok=True)

# Slide palette; the Beamer theme and the TikZ diagrams use the same values
# (presentation_aor/diagrams/slide_colors.tex).
BG, SURF, FG, MUTED, GRID = "#0E1117", "#161B22", "#E6EDF3", "#9DA7B3", "#2A313A"
BLUE, ORANGE, GREEN, PURPLE, YELLOW, GREY = ("#58A6FF", "#F0883E", "#3FB950",
                                             "#D2A8FF", "#E3B341", "#8B949E")
# One colour per model in every chart of the talk.
MCOL = {"S-AttnCNP": BLUE, "RecCNP": ORANGE, "S-RecCNP": GREEN, "PFN": PURPLE,
        "S-AttnLNP": GREY, "S-RecLNP": GREY, "RecLNP": GREY}

# Slide geometry (metropolis, 16:9, 11 pt): the text block is 14.0 cm wide and
# about 6.8 cm tall under the frame title.
FULL = (5.45, 2.35)      # full text width, leaving room for one line of text
COL  = (3.3, 2.45)       # a 0.6\textwidth column, next to a column of bullets

plt.rcParams.update({
    "font.family": "TeX Gyre Heros", "font.size": 10,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "axes.titlecolor": FG, "axes.titlesize": 10, "axes.labelsize": 9.5,
    "axes.titlelocation": "left", "axes.titlepad": 6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": FG,
    "pdf.fonttype": 42, "figure.dpi": 150,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=300)
    plt.close(fig)
    print(f"  {name}")


# --------------------------------------------------------------------------- #
# Results (same loaders as make_tables.py)
# --------------------------------------------------------------------------- #
def load(group):
    f = os.path.join(EV, group, "results.csv")
    return list(csv.DictReader(open(f))) if os.path.exists(f) else None


def load_dev(group):
    base, extra = load(group), load(group + "_srec")
    if base is None or extra is None:
        return base or extra
    have = {r["model"] for r in base}
    return base + [r for r in extra if r["model"] not in have]


def load_seeds(group):
    """Mean over evaluation seeds, then mean and sd over training seeds."""
    f = os.path.join(EV, group, "results_per_seed.csv")
    if not os.path.exists(f):
        return None
    acc = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(f)):
        acc[(r["model"], r["test"], r["metric"], r["x"])][r["seed"].split(".")[1]].append(float(r["value"]))
    rows = []
    for (m, te, me, x), per in acc.items():
        v = [st.mean(z) for z in per.values()]
        sd = float("nan") if any(z != z for z in v) else (st.stdev(v) if len(v) > 1 else 0.0)
        rows.append({"model": m, "test": te, "metric": me, "x": x, "mean": st.mean(v), "std": sd})
    return rows


def get(rows, model, test, metric):
    r = next((x for x in rows or [] if x["model"] == model and x["test"] == test
              and x["metric"] == metric), None)
    if r is None:
        return None
    m, s = float(r["mean"]), float(r["std"])
    return None if m != m else (m, s)


def mae(rows, m, region="overall"):  return get(rows, m, "region_mae", region)
def noise(rows, m):                   return get(rows, m, "acoustic_reliance", "noise_ratio")
def order(rows, m):                   return get(rows, m, "temporal_shuffle", "shuffle_ratio")


# The label "rcnp" is the flat recurrent model on the development set and the
# spatial one on B1 and B2, as in make_tables.py.
DEV   = {"spatial_cnp": "S-AttnCNP", "rcnp": "RecCNP", "spatial_rcnp": "S-RecCNP",
         "spatial_anp": "S-AttnLNP", "spatial_ranp": "S-RecLNP", "ranp": "RecLNP"}
BENCH = {"pfn": "PFN", "rcnp": "S-RecCNP", "cnp_ffn": "S-AttnCNP", "ranp": "S-RecLNP"}


def bar_labels(ax, xs, vals, fmt="{:.1f}", dy=3, color=FG, size=9):
    for x, v in zip(xs, vals):
        ax.annotate(fmt.format(v), (x, v), xytext=(0, dy), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size, color=color)


def unity(ax):
    """Dashed line at a ratio of 1 (the input is not used); explained by note()."""
    ax.axhline(1.0, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)


def note(fig, text):
    fig.text(0.995, 0.012, text, ha="right", va="bottom", fontsize=8.5, color=MUTED)


def ratio_fmt(v):
    return f"×{v:.2f}" if v < 2 else f"×{v:.1f}"


# --------------------------------------------------------------------------- #
# Raw deployments
# --------------------------------------------------------------------------- #
B1 = "data/pfn10kd/hermite_distinct"
_B1 = {int(re.search(r"position_set_(\d+)$", d).group(1)): d for d in glob.glob(f"{B1}/position_set_*")}


def b1_deployment(i):
    base = f"{_B1[i]}/channel_option_0.1/random"
    return (np.load(f"{base}/channel_info/sensor_positions_0.1.npy"),
            np.load(f"{base}/trajectory/trajectories.npy"))


def dev_deployment(variant, i):
    base = f"data/random_task/{variant}/position_set_{i:02d}/channel_option_0.1/random"
    return (np.load(f"{base}/channel_info/sensor_positions_0.1.npy"),
            np.load(f"{base}/trajectory/trajectories.npy"))


def map_axes(ax, lim):
    ax.set_aspect("equal"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xticks([-400, 0, 400]); ax.set_yticks([-400, 0, 400])
    ax.grid(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


# --------------------------------------------------------------------------- #
# Slide figures
# --------------------------------------------------------------------------- #
def s01_title_art(sets=range(11)):
    """Decorative strip for the bottom of the title slide (full paper width,
    1.9 cm tall): arrays and trajectories of several B1 deployments, true to
    scale. Each deployment is clipped to a 760 m square so they do not overlap."""
    fig = plt.figure(figsize=(6.3, 0.75))
    ax = fig.add_axes((0, 0, 1, 1)); ax.axis("off")
    half, gap = 380, 40
    for k, i in enumerate(sets):
        sp, tr = b1_deployment(i)
        dx = (k - (len(sets) - 1) / 2) * (2 * half + gap)
        box = plt.Rectangle((dx - half, -half), 2 * half, 2 * half, transform=ax.transData)
        for j in range(tr.shape[1]):
            ln, = ax.plot(tr[0, j] + dx, tr[1, j], color=BLUE, lw=0.7, alpha=0.55)
            ln.set_clip_path(box)
        ax.scatter(sp[0] + dx, sp[1], marker="^", s=6, color=ORANGE, alpha=0.9, linewidths=0)
    w = len(sets) * (2 * half + gap) / 2
    ax.set_xlim(-w, w); ax.set_ylim(-w * 0.75 / 6.3, w * 0.75 / 6.3)
    save(fig, "s01_title_art")


def s02_task(sets=(0, 5, 11), n_ctx=10):
    """Each deployment is a task; the context is the first fixes of a transit."""
    fig, axes = plt.subplots(1, len(sets), figsize=FULL, sharex=True, sharey=True)
    for k, (ax, i) in enumerate(zip(axes, sets)):
        sp, tr = b1_deployment(i)
        for j in range(tr.shape[1]):
            ax.plot(tr[0, j], tr[1, j], color=BLUE, lw=1.0, alpha=0.45 if k == 0 and j == 0 else 0.8, zorder=2)
        ax.scatter(sp[0], sp[1], marker="^", s=26, color=ORANGE, edgecolor=BG, linewidth=0.5, zorder=4)
        if k == 0:
            x, y = tr[0, 0], tr[1, 0]
            ax.scatter(x[n_ctx::2], y[n_ctx::2], s=7, facecolor=BG, edgecolor=FG, linewidth=0.6, zorder=5)
            ax.scatter(x[:n_ctx], y[:n_ctx], s=11, color=YELLOW, edgecolor=BG, linewidth=0.3, zorder=6)
        ax.set_title(f"deployment {k + 1}", fontsize=9.5, color=MUTED)
        map_axes(ax, 700)
    axes[0].set_ylabel("y [m]")
    handles = [Line2D([], [], marker="^", ls="", color=ORANGE, markersize=6, label="hydrophones"),
               Line2D([], [], color=BLUE, lw=1.5, label="source trajectories"),
               Line2D([], [], marker="o", ls="", color=YELLOW, markersize=5, label=f"context: first {n_ctx} fixes, position known"),
               Line2D([], [], marker="o", ls="", markerfacecolor=BG, markeredgecolor=FG, markersize=5, label="targets: position to predict")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.19, 1, 0.96), w_pad=0.6)
    save(fig, "s02_task")


def s03_two_models():
    """The hook: similar error, opposite mechanisms (shared development set)."""
    rows = load_dev("s4_family")
    ms = ["spatial_cnp", "rcnp"]
    names = [DEV[m] for m in ms]
    cols = [MCOL[n] for n in names]
    panels = [("Error [m]", [mae(rows, m) for m in ms], False),
              ("Acoustics replaced by noise:\nerror multiplied by", [noise(rows, m) for m in ms], True),
              ("Context order shuffled:\nerror multiplied by", [order(rows, m) for m in ms], True)]
    fig, axes = plt.subplots(1, 3, figsize=FULL)
    for ax, (title, vals, ratio) in zip(axes, panels):
        v = [z[0] for z in vals]
        e = None if ratio else [z[1] for z in vals]
        ax.bar([0, 1], v, 0.62, color=cols, yerr=e, ecolor=MUTED, capsize=3, linewidth=0)
        if ratio:
            for x_, z in zip([0, 1], v):
                ax.annotate(ratio_fmt(z), (x_, z), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9)
            unity(ax)
        else:
            bar_labels(ax, [0, 1], v, dy=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(names, fontsize=9)
        ax.set_title(title, fontsize=9.5, loc="left", linespacing=1.15)
        ax.set_ylim(0, max(v) * 1.28)
        ax.grid(axis="x", visible=False)
    note(fig, "dashed line: ×1, the model does not use that input")
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.6)
    save(fig, "s03_two_models")


def s03b_noise_ratio():
    """Slide version of Fig. 4: error against the noise ratio, every model that
    learned the task (the flat attentive ones, 80 and 138 m, did not)."""
    rows = load_dev("s4_family")
    pts = [(noise(rows, m)[0], mae(rows, m)[0], DEV[m]) for m in DEV if mae(rows, m) and noise(rows, m)]
    fig, ax = plt.subplots(figsize=COL)
    ax.axvspan(0.85, 2.0, color=ORANGE, alpha=0.12, linewidth=0)
    ax.text(0.87, 1.02, "shaded: does not use the acoustics", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=8.5, color=ORANGE)
    for x, y, n in pts:
        main = n in ("S-AttnCNP", "RecCNP", "S-RecCNP")
        ax.scatter(x, y, s=46 if main else 26, color=MCOL[n], edgecolor=BG, linewidth=0.8, zorder=3)
        right = x > 10
        ax.annotate(n, (x, y), xytext=(-7 if right else 7, 0), textcoords="offset points",
                    ha="right" if right else "left", va="center",
                    fontsize=9 if main else 8.5, color=FG if main else MUTED)
    ax.set_xscale("log"); ax.set_xlim(0.85, 40)
    ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel("noise ratio (error with noise / error)")
    ax.set_ylabel("error [m]")
    ax.set_ylim(0, max(p[1] for p in pts) * 1.12)
    fig.tight_layout()
    save(fig, "s03b_noise_ratio")


def s04_shared_vs_own(dep=(0, 1, 2), n_traj=14):
    """Where the trajectory shortcut comes from: deployments that reuse the same
    paths (development set, shared) against deployments with their own."""
    acol = [ORANGE, GREEN, PURPLE]
    fig, axes = plt.subplots(1, 2, figsize=FULL, sharex=True, sharey=True)
    for ax, variant, title in ((axes[0], "hermite_shared", "Shared paths"),
                               (axes[1], "hermite_distinct", "Own paths")):
        for k, i in enumerate(dep):
            sp, tr = dev_deployment(variant, i)
            shared = variant == "hermite_shared"
            if not shared or k == 0:
                for j in range(n_traj):
                    ax.plot(tr[0, j], tr[1, j], lw=0.9, zorder=2,
                            color=BLUE if shared else acol[k], alpha=0.8 if shared else 0.7)
            ax.scatter(sp[0], sp[1], marker="^", s=24, color=acol[k], edgecolor=BG, linewidth=0.5, zorder=4)
        ax.set_title(title, fontsize=9.5)
        map_axes(ax, 720)
        ax.set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    handles = [Line2D([], [], marker="^", ls="", color=c, markersize=6, label=f"array {k + 1}")
               for k, c in enumerate(acol)]
    handles.append(Line2D([], [], color=BLUE, lw=1.5, label="left: one set of\npaths for all arrays"))
    handles.append(Line2D([], [], color=MUTED, lw=1.5, label="right: each array's\nown paths, in its colour"))
    fig.legend(handles=handles, loc="center right", ncol=1, fontsize=8.5, bbox_to_anchor=(1.0, 0.5),
               handletextpad=0.5, labelspacing=0.8)
    fig.tight_layout(rect=(0, 0, 0.73, 1), w_pad=0.8)
    save(fig, "s04_shared_vs_own")


def s04b_trajectories(n_sets=6):
    """Slide version of Fig. 2b: Hermite trajectories, one with its 50 points."""
    sp, _ = b1_deployment(0)
    fig, ax = plt.subplots(figsize=(2.75, 2.45))
    paths = []
    for i in range(n_sets):
        _, tr = b1_deployment(i)
        paths += [(tr[0, j], tr[1, j]) for j in range(tr.shape[1])]
    for x, y in paths:
        ax.plot(x, y, color=BLUE, lw=0.8, alpha=0.45, zorder=2)
    # Highlight the path that turns most, to show how erratic they can be.
    turn = [np.abs(np.diff(np.unwrap(np.arctan2(np.diff(y), np.diff(x))))).sum() for x, y in paths]
    hx, hy = paths[int(np.argmax(turn))]
    ax.plot(hx, hy, color=YELLOW, lw=1.5, zorder=4)
    ax.scatter(hx[::2], hy[::2], s=6, color=YELLOW, zorder=5, linewidths=0)
    ax.scatter(sp[0], sp[1], marker="^", s=22, color=ORANGE, edgecolor=BG, linewidth=0.5, zorder=3)
    map_axes(ax, 720)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    fig.tight_layout()
    save(fig, "s04b_trajectories")


def s06_ab():
    """Data-side control: retrain with shared or with own trajectories."""
    A, B = load_dev("s4_family"), load_dev("ab_distinct")
    ms = ["spatial_cnp", "rcnp", "spatial_rcnp"]
    fig, ax = plt.subplots(figsize=FULL)
    w = 0.36
    for i, m in enumerate(ms):
        n = DEV[m]; c = MCOL[n]
        for k, (rows, lab) in enumerate(((A, "shared"), (B, "own"))):
            v, s = mae(rows, m)
            x = i + (k - 0.5) * w
            ax.bar(x, v, w * 0.9, yerr=s, ecolor=MUTED, capsize=3, linewidth=1.2,
                   color=c if k == 0 else BG, edgecolor=c, hatch=None if k == 0 else "////")
            ax.annotate(f"{v:.1f}", (x, v + s), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color=FG)
        nz_a, nz_b = noise(A, m)[0], noise(B, m)[0]
        uses = nz_b > 2
        ax.text(i, -0.20, f"noise ratio {ratio_fmt(nz_a)} → {ratio_fmt(nz_b)}",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5,
                color=MUTED if uses else ORANGE)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels([DEV[m] for m in ms], fontsize=9.5)
    ax.set_ylabel("error [m]")
    ax.set_ylim(0, 66)
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(facecolor=MUTED, edgecolor=MUTED, label="trained with shared trajectories"),
                       Patch(facecolor=BG, edgecolor=MUTED, hatch="////", label="trained with own trajectories")],
              loc="upper left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "s06_ab")


def s07_front_end_pair():
    """Same data, with and without the spatial front end (development set)."""
    rows = load_dev("s4_family")
    ms = ["rcnp", "spatial_rcnp"]
    names = [DEV[m] for m in ms]; cols = [MCOL[n] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=COL)
    v = [mae(rows, m) for m in ms]
    axes[0].bar([0, 1], [z[0] for z in v], 0.62, yerr=[z[1] for z in v], color=cols,
                ecolor=MUTED, capsize=3, linewidth=0)
    bar_labels(axes[0], [0, 1], [z[0] for z in v], dy=9)
    axes[0].set_title("Error [m]", fontsize=9.5)
    axes[0].set_ylim(0, max(z[0] for z in v) * 1.3)
    r = [noise(rows, m)[0] for m in ms]
    axes[1].bar([0, 1], r, 0.62, color=cols, linewidth=0)
    for x_, z in zip([0, 1], r):
        axes[1].annotate(ratio_fmt(z), (x_, z), xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=9)
    unity(axes[1])
    axes[1].set_title("Noise ratio", fontsize=9.5)
    axes[1].set_ylim(0, max(r) * 1.25)
    for ax in axes:
        ax.set_xticks([0, 1]); ax.set_xticklabels(names, fontsize=8.5)
        ax.grid(axis="x", visible=False)
    note(fig, "dashed line: ×1, acoustics unused")
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
    save(fig, "s07_front_end_pair")


def s08_regions():
    """Slide version of Fig. 5: B1 training ring, interp disk, extrap outside."""
    sp = json.load(open(f"{B1}/processed/geometry_split/splits.json"))
    lab = {int(k): v["region"] for k, v in sp["labels"].items()}
    pos = {i: b1_deployment(i)[0][:2].T for i in _B1}
    cen = {i: p.mean(0) for i, p in pos.items()}
    train = np.array([cen[i] for i in sp["train"]])
    hv = ConvexHull(train).vertices
    hull = train[np.r_[hv, hv[:1]]]
    fig, ax = plt.subplots(figsize=COL)
    for key, col, txt in (("train", GREY, "training"), ("interp", BLUE, "held out, inside\n(interp)"),
                          ("extrap", ORANGE, "held out, outside\n(extrap)")):
        P = train if key == "train" else np.array([cen[i] for i in lab if lab[i] == key])
        ax.scatter(P[:, 0], P[:, 1], s=1.0, color=col, linewidths=0, label=f"{txt}: {len(P):,}",
                   rasterized=True)
    ax.plot(hull[:, 0], hull[:, 1], color=FG, lw=0.9, label="training hull")
    lim = np.abs(np.array(list(cen.values()))).max() * 1.05
    ax.set_aspect("equal"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xticks([-400, 0, 400]); ax.set_yticks([-400, 0, 400]); ax.grid(False)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("B1: array centroids, 10,000 deployments", fontsize=9.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, markerscale=5,
              handlelength=1.0, handletextpad=0.5, labelspacing=0.9)
    fig.tight_layout()
    save(fig, "s08_regions")


def s08_tie_vs_order():
    """B1 and B2: the PFN and the S-RecCNP tie in error, but only the recurrent
    model depends on the order of its context (prefix regime, 3 training seeds)."""
    groups = (("B1: layouts", load_seeds("b1_prefix")),
              ("B2: environments", load_seeds("b2_prefix")))
    ms = ["pfn", "rcnp"]
    fig, (axE, axO) = plt.subplots(1, 2, figsize=FULL)
    w = 0.36
    for ax, what in ((axE, "mae"), (axO, "order")):
        for g, (gname, rows) in enumerate(groups):
            for k, m in enumerate(ms):
                n = BENCH[m]; x = g + (k - 0.5) * w
                if what == "mae":
                    v, s = mae(rows, m)
                    ax.bar(x, v, w * 0.9, yerr=s, color=MCOL[n], ecolor=MUTED, capsize=3, linewidth=0,
                           label=n if g == 0 else None)
                    ax.annotate(f"{v:.1f}", (x, v + s), xytext=(0, 3), textcoords="offset points",
                                ha="center", va="bottom", fontsize=9)
                else:
                    v = order(rows, m)[0]
                    ax.bar(x, v, w * 0.9, color=MCOL[n], linewidth=0)
                    ax.annotate(ratio_fmt(v), (x, v), xytext=(0, 3), textcoords="offset points",
                                ha="center", va="bottom", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels([g[0] for g in groups], fontsize=9)
        ax.grid(axis="x", visible=False)
    axE.set_title("Error [m]", fontsize=9.5); axE.set_ylim(0, 34)
    axO.set_title("Context order shuffled: error ×", fontsize=9.5); axO.set_ylim(0, 8.2)
    unity(axO)
    h, l = axE.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    note(fig, "dashed line: ×1, the order is not used · prefix regime, 3 training seeds")
    fig.tight_layout(rect=(0, 0.07, 1, 0.9), w_pad=2.5)
    save(fig, "s08_tie_vs_order")


def s08b_benchmarks_full():
    """Slide version of Fig. 6: every spatial model, prefix- and calibration-
    trained, both benchmarks."""
    specs = (("B1: unseen layouts", "b1_prefix", "b1_calib"),
             ("B2: unseen environments", "b2_prefix", "b2_calib"))
    ms = ["pfn", "rcnp", "cnp_ffn"]
    fig, axes = plt.subplots(1, 2, figsize=FULL, sharey=True)
    w = 0.38
    for ax, (title, gp, gc) in zip(axes, specs):
        P, C = load_seeds(gp), load_seeds(gc)
        for i, m in enumerate(ms):
            n = BENCH[m]; c = MCOL[n]
            for k, rows in enumerate((P, C)):
                z = mae(rows, m)
                if not z: continue
                x = i + (k - 0.5) * w
                ax.bar(x, z[0], w * 0.9, color=c if k == 0 else BG, edgecolor=c, linewidth=1.2,
                       hatch=None if k == 0 else "////")
                ax.annotate(f"{z[0]:.1f}", (x, z[0]), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([BENCH[m] for m in ms], fontsize=9)
        ax.set_title(title, fontsize=9.5); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("error [m]"); axes[0].set_ylim(0, 38)
    fig.legend(handles=[Patch(facecolor=MUTED, edgecolor=MUTED, label="trained with prefix context"),
                        Patch(facecolor=BG, edgecolor=MUTED, hatch="////", label="trained with calibration context")],
               loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "s08b_benchmarks_full")


# --------------------------------------------------------------------------- #
# Backup figures (appendices)
# --------------------------------------------------------------------------- #
def bk_ablation():
    """Appendix A: ablation of the spatial front end (S-AttnCNP, shared dev set)."""
    rows = load("s4_ablation")
    order_ = [("full", "full front end"), ("mean_pool", "mean instead of attention pooling"),
              ("no_attention", "no cross-sensor attention"), ("no_position", "no position encoding"),
              ("no_tokenize", "no per-sensor tokens")]
    vals = [(lab, mae(rows, k)) for k, lab in order_ if mae(rows, k)]
    fig, ax = plt.subplots(figsize=FULL)
    y = np.arange(len(vals))[::-1]
    ax.barh(y, [v[1][0] for v in vals], 0.6, xerr=[v[1][1] for v in vals], ecolor=MUTED, capsize=3,
            color=[BLUE if v[0] == "full front end" else GREY for v in vals], linewidth=0)
    for yy, (lab, (m, s)) in zip(y, vals):
        ax.annotate(f"{m:.1f}", (m + s, yy), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([v[0] for v in vals], fontsize=9)
    ax.set_xlabel("error [m]"); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(v[1][0] + v[1][1] for v in vals) * 1.15)
    fig.tight_layout()
    save(fig, "bk_ablation")


def bk_latent():
    """Appendix B: latent models decoded from the prior (as reported) and from
    the posterior (as trained)."""
    f = os.path.join(EV, "latent_gap_v2", "results.csv")
    rows = {r["model"]: r for r in csv.DictReader(open(f))}
    ms = [("spatial_anp", "S-AttnLNP"), ("flat_anp", "AttnLNP")]
    fig, ax = plt.subplots(figsize=COL)
    w = 0.36
    for i, (k, n) in enumerate(ms):
        r = rows[k]
        for j, (key, col, lab) in enumerate((("prior", GREY, "z from the prior (reported)"),
                                             ("post", BLUE, "z from the posterior (training)"))):
            m, s = float(r[f"{key}_mean"]), float(r[f"{key}_std"])
            x = i + (j - 0.5) * w
            ax.bar(x, m, w * 0.9, yerr=s, color=col, ecolor=MUTED, capsize=3, linewidth=0,
                   label=lab if i == 0 else None)
            ax.annotate(f"{m:.0f}", (x, m + s), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels([n for _, n in ms])
    ax.set_ylabel("error [m]"); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_ylim(0, 230)
    fig.tight_layout()
    save(fig, "bk_latent")


def bk_b2_depth():
    """B2 by water depth (prefix regime): the pooled tie hides a crossover."""
    rows = load_seeds("b2_prefix")
    ms = ["pfn", "rcnp"]
    fig, ax = plt.subplots(figsize=COL)
    w = 0.36
    for g, reg in enumerate(("shallow", "deep")):
        for k, m in enumerate(ms):
            n = BENCH[m]; v, s = mae(rows, m, reg)
            x = g + (k - 0.5) * w
            ax.bar(x, v, w * 0.9, yerr=s, color=MCOL[n], ecolor=MUTED, capsize=3, linewidth=0,
                   label=n if g == 0 else None)
            ax.annotate(f"{v:.1f}", (x, v + s), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["shallow half", "deep half"])
    ax.set_ylabel("error [m]"); ax.set_ylim(0, 40); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    fig.tight_layout()
    save(fig, "bk_b2_depth")


def bk_sensor_dropout():
    """B1, prefix regime: error as hydrophones are removed from the array."""
    P, R = load_seeds("b1_prefix"), load_seeds("b1_ranp")
    fig, ax = plt.subplots(figsize=COL)
    for m, rows, mk in (("pfn", P, "o"), ("rcnp", P, "s"), ("cnp_ffn", P, "^"), ("ranp", R, "D")):
        pts = sorted((float(x["x"]), float(x["mean"]), float(x["std"]))
                     for x in rows or [] if x["model"] == m and x["test"] == "sensor_dropout")
        if not pts: continue
        xs, ys, es = (np.array(v) for v in zip(*pts))
        n = BENCH[m]
        ax.errorbar(xs, ys, yerr=es, color=MCOL[n], marker=mk, markersize=4, lw=1.4,
                    capsize=2, elinewidth=0.8, label=n)
    ax.set_xlabel("hydrophones removed (of 10)"); ax.set_ylabel("error [m]")
    ax.set_xticks([0, 1, 2, 4, 6])
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    save(fig, "bk_sensor_dropout")


if __name__ == "__main__":
    print(f"Writing slide figures to {OUT}:")
    s01_title_art(); s02_task(); s03_two_models(); s03b_noise_ratio()
    s04_shared_vs_own(); s04b_trajectories(); s06_ab(); s07_front_end_pair()
    s08_regions(); s08_tie_vs_order(); s08b_benchmarks_full()
    bk_ablation(); bk_latent(); bk_b2_depth(); bk_sensor_dropout()
