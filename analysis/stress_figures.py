"""How failure unfolds: figures of the stress-test paper, from the saved result files only (no model is run).

    python3 -m analysis.stress_figures

fig_confidence       macro F1 and mean top-class probability against severity (clean training)
fig_recall           recall of every activity against severity (deep networks, clean training)
fig_collapse_arrows  fault power needed for collapse, clean to augmented training, with the range over seeds
"""
import argparse
import glob
import os

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from analysis import plot_style as ps
from analysis import stress_summary as ss

FAMILY = {"Deep networks": (ss.DEEP, "#2a78d6", "o"), "Random Forest": (["rf"], "#eda100", "D")}
# Sequential recall scale: high recall fades toward white so failure stands out.
SEQ = LinearSegmentedColormap.from_list(
    "recall", ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6",
               "#4292c6", "#2171b5", "#08519c", "#08306b"]).reversed()


def fig_confidence(df, out):
    d = df[df.regime == "clean"].assign(confidence=lambda x: 1 - x.msp)
    # mean over subjects within a model-seed run, then over the runs of a family
    runs = d.groupby(["dataset", "fault", "model", "seed", "sev_idx"])[["f1", "confidence"]].mean()
    fig, axes = ps.plt.subplots(4, 4, figsize=(ps.TEXT, 5.4), sharex=True, sharey=True)
    for i, ds in enumerate(ss.DATASETS):
        for j, f in enumerate(ss.FAULTS):
            ax = axes[i, j]
            for models, color, marker in FAMILY.values():
                r = runs.loc[ds]
                r = r[r.index.get_level_values("model").isin(models)]
                m = r.loc[["clean", f]].groupby("sev_idx").mean() * 100
                ax.plot(m.index, m.f1, color=color, marker=marker, ms=2.4, lw=1.2)
                ax.plot(m.index, m.confidence, color=color, ls=(0, (3, 1.6)), lw=1.2)
            if i == 0:
                ax.set_title(ps.LABEL[f])
            if j == 0:
                ax.set_ylabel(f"{ps.LABEL[ds]}\n(%)")
            ax.set_xticks([0, 3, 6, 9], ["clean", "3", "6", "9"])
            ax.set_ylim(0, 103)
    for ax in axes[-1]:
        ax.set_xlabel("severity level")
    handles = [Line2D([], [], color=c, marker=mk, ms=3, label=f"{name}: macro F1")
               for name, (_, c, mk) in FAMILY.items()]
    handles += [Line2D([], [], color=c, ls=(0, (3, 1.6)), label=f"{name}: confidence")
                for name, (_, c, _) in FAMILY.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.5, w_pad=0.5)
    ps.savefig(fig, os.path.join(out, "fig_confidence"))


def recalls(results):
    """-> {(dataset, fault): array (classes, 10 levels)}: recall over pooled test windows, mean over the deep
    clean-trained model-seed runs. Level 0 is the clean recording."""
    table = {}
    for ds in ss.DATASETS:
        runs = {f: [] for f in ss.FAULTS}
        for path in sorted(glob.glob(os.path.join(results, ds, "preds_seed*.npz"))):
            if path.endswith("_rf.npz"):
                continue
            z = np.load(path)
            pred = z[next(k for k in z.files if k.endswith("__clean"))]
            y, cond = z["y"], [str(c).split("|") for c in z["cond"]]
            where = {(c[0], int(c[1])): i for i, c in enumerate(cond)}
            for f in ss.FAULTS:
                idx = [where[("clean", 0)]] + [where[(f, lvl)] for lvl in range(1, 10)]
                runs[f].append([[np.mean(pred[i][y == k] == k) if (y == k).any() else np.nan for i in idx]
                                for k in range(len(ss.CLASSES[ds]))])
        for f in ss.FAULTS:
            table[(ds, f)] = np.mean(runs[f], axis=0)
    return table


def collapse_level(curves, ds, f):
    """First level at which the mean macro F1 of the deep networks is 10 points below clean (None: never)."""
    c = curves.loc[ds]
    c = c[c.index.get_level_values("model").isin(ss.DEEP)].xs("clean", level="regime")
    clean = c.xs("clean", level="fault").mean()
    f1 = c.xs(f, level="fault").groupby("sev_idx").mean()
    below = f1[f1 <= clean - 0.10]
    return int(below.index[0]) if len(below) else None


def fig_recall(table, curves, out):
    heights = [len(ss.CLASSES[ds]) + 1.4 for ds in ss.DATASETS]
    fig = ps.plt.figure(figsize=(ps.TEXT, 5.8))
    gs = fig.add_gridspec(4, 4, left=0.135, right=0.995, top=0.945, bottom=0.180,
                          height_ratios=heights, hspace=0.085, wspace=0.055)
    cmap = SEQ.copy()
    cmap.set_bad("#bbbbbb")
    collapse_color = "#D55E00"
    axes = np.empty((4, 4), dtype=object)
    for i, ds in enumerate(ss.DATASETS):
        names = [c.replace("walking_downstairs", "walk down").replace("_", " ") for c in ss.CLASSES[ds]]
        for j, f in enumerate(ss.FAULTS):
            ax = fig.add_subplot(gs[i, j])
            axes[i, j] = ax
            ax.grid(False)
            ax.imshow(100 * table[(ds, f)], cmap=cmap, vmin=0, vmax=100, aspect="auto",
                      interpolation="nearest")
            n = len(names)
            for gx in np.arange(0.5, 9.5, 1.0):
                ax.axvline(gx, color="white", lw=0.35, alpha=0.35, zorder=2)
            for gy in np.arange(0.5, n - 0.5, 1.0):
                ax.axhline(gy, color="white", lw=0.35, alpha=0.35, zorder=2)
            level = collapse_level(curves, ds, f)
            if level is not None:                       # marker on the left edge of the first collapsed column
                x = level - 0.5
                ax.axvline(x, color="white", lw=2.1, alpha=0.8, zorder=4)
                ax.axvline(x, color=collapse_color, lw=1.0, ls=(0, (3.2, 1.6)), zorder=5)
                ax.plot(x, -0.48, marker="v", ms=3.2, color=collapse_color,
                        markeredgecolor="white", markeredgewidth=.35, clip_on=False, zorder=6)
            ax.set_yticks(range(n), names if j == 0 else [], fontsize=6.8)
            if j == 0:                                  # highlight the activity discussed in the results
                for lab in ax.get_yticklabels():
                    if lab.get_text() == "standing":
                        lab.set_fontweight("bold")
            ax.tick_params(length=0, pad=2)
            if i == len(ss.DATASETS) - 1:
                ax.set_xticks([0, 3, 6, 9], ["clean", "3", "6", "9"])
            else:
                ax.set_xticks([])
            if i == 0:
                ax.set_title(ps.LABEL[f], pad=3, fontsize=8.5)
            if j == 0:
                ax.annotate(ps.LABEL[ds], (-0.60, 0.5), xycoords="axes fraction", rotation=90,
                            va="center", ha="center", fontsize=8.2, fontweight="bold")
            for sp in ax.spines.values():
                sp.set_visible(False)
    fig.text(0.565, 0.132, "severity level", ha="center", va="center", fontsize=8)
    cax = fig.add_axes([0.20, 0.055, 0.42, 0.014])
    bar = fig.colorbar(ps.plt.cm.ScalarMappable(norm=ps.plt.Normalize(0, 100), cmap=cmap),
                       cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, width=.4, pad=1.5, labelsize=7)
    bar.set_label("recall (%)", labelpad=2, fontsize=8)
    lx0, lx1, ly = 0.70, 0.745, 0.062
    fig.add_artist(Line2D([lx0, lx1], [ly, ly], transform=fig.transFigure,
                          color=collapse_color, lw=1.0, ls=(0, (3.2, 1.6))))
    fig.add_artist(Line2D([(lx0 + lx1) / 2], [ly], transform=fig.transFigure,
                          color=collapse_color, marker="v", ms=3.2,
                          markeredgecolor="white", markeredgewidth=.35, ls="none"))
    fig.text(lx1 + 0.012, ly, "deep-network collapse point", va="center", ha="left",
             fontsize=7, color="#333333")
    ps.savefig(fig, os.path.join(out, "fig_recall"))


def fig_collapse_arrows(curves, out):
    col = ss.collapse_table(curves).set_index(["dataset", "model", "regime", "fault"])
    faults = ["drift", "awgn", "spikes"]
    fig, axes = ps.plt.subplots(1, 4, figsize=(ps.TEXT, 3.0), sharex=True, sharey=True)

    # plotted position: fault power relative to signal power in dB (minus the signal-to-fault ratio), so that further
    # right means that a stronger fault is needed; the ticks are labelled as percentages of the signal power
    def tolerated(fault, pos):
        return -ss.physical(fault, min(max(pos, 1), 9))[1]

    percent = [3, 10, 30, 100, 300]

    for ax, ds in zip(axes, ss.DATASETS):
        for y0, f in enumerate(faults):
            for k, m in enumerate(ss.MODELS):
                color, marker = ss.STYLE[m]
                y = y0 + (k - 1.5) * 0.2
                a, b = col.loc[(ds, m, "clean", f)], col.loc[(ds, m, "aug", f)]
                ax.annotate("", xy=(-b.db, y), xytext=(-a.db, y),
                            arrowprops=dict(arrowstyle="->", color=color, lw=0.9, shrinkA=2.5, shrinkB=2.5,
                                            mutation_scale=6))
                for r, face in ((a, color), (b, "white")):
                    ax.plot([tolerated(f, r.pos_min), tolerated(f, r.pos_max)], [y, y], color=color, lw=3.2, alpha=0.28,
                            solid_capstyle="butt")
                    ax.plot(-r.db, y, marker=marker, ms=4.2, mfc=face, mec=color, mew=0.9, ls="none")
                    if r.bound == "never":
                        ax.annotate("*", (-r.db, y), xytext=(4, -4), textcoords="offset points", color="#333333")
            if y0:
                ax.axhline(y0 - 0.5, color="#dddddd", lw=0.6)
        ax.set_title(ps.LABEL[ds])
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.axvline(0, color="#999999", lw=0.6)
        ax.set_xticks([10 * np.log10(v / 100) for v in percent], percent)
        ax.set_xlim(-19, 8)
        ax.set_xlabel("fault power at collapse\n(% of signal)")
    axes[0].set_yticks(range(3), [ps.LABEL[f] for f in faults])
    axes[0].set_ylim(2.5, -0.5)
    handles = [Line2D([], [], color=ss.STYLE[m][0], marker=ss.STYLE[m][1], ls="none", ms=4, label=ss.NAME[m])
               for m in ss.MODELS]
    handles += [Line2D([], [], color="#555555", marker="o", ls="none", ms=4, mfc=face, label=lab)
                for face, lab in (("#555555", "clean training"), ("white", "augmented training"))]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.54, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=0.5)
    ps.savefig(fig, os.path.join(out, "fig_collapse_arrows"))


def main(results, figures):
    ps.use()
    df, curves = ss.load(results)
    fig_confidence(df, figures)
    fig_recall(recalls(results), curves, figures)
    fig_collapse_arrows(curves, figures)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/stress/results_stress")
    ap.add_argument("--figures", default="report/paper_cvpr/fig")
    a = ap.parse_args()
    main(a.results_dir, a.figures)
