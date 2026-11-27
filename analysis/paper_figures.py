"""Paper figures from the per-dataset analysis CSVs (no retraining).

    python3 -m analysis.paper_figures \
        --roots results_kaggle/uci_har/extracted/out results_kaggle/motionsense_wisdm/extracted/out \
        --out report/paper/figures

Every <root>/<dataset>/ that holds analysis outputs is used, so a merged results tree with more
datasets (e.g. PAMAP2) adds rows without code changes.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from analysis import plot_style as ps

KF_VARIANTS = [  # (key in paired_vs_v0.csv, label)
    ("v1_signal_kalman_adaptive", "Signal KF (adaptive)"),
    ("v2_pre_fixed_plugin", "Feature KF, frozen"),
    ("v2_pre_fixed_e2e", "Feature KF, trained"),
    ("v3_post_fixed_plugin", "Embedding KF, frozen"),
    ("v3_post_fixed_e2e", "Embedding KF, trained"),
]


GRID_PREPS = ["none", "butterworth", "kalman_rts", "baseline", "hampel", "interpolate"]
HO_BARS = [("clean", "Clean training", "#4D4D4D"), ("filter", "Filter, no training on $h$", "#E69F00"),
           ("without", "Aug. without $h$", "#56B4E9"), ("with", "Aug. with $h$", "#0072B2")]
HO_FILTER = {"awgn": "clean_sigkf", "drift": "clean_chain", "spikes": "clean_sigkf", "dropout": "clean_sigkf"}
FAULT_COLOR = {"awgn": "#0072B2", "drift": "#D55E00", "spikes": "#009E73", "dropout": "#CC79A7"}


def find_datasets(roots):
    found = {}
    for root in roots:
        for d in ps.DATASETS:
            p = os.path.join(root, d)
            if os.path.exists(os.path.join(p, "analysis", "aggregate.csv")):
                found[d] = p
    return found


def pretty_candidate(c):
    b, t, s = c.split("|")
    stage = {"hmm": "HMM", "ema": "EMA", "ma": "MA", "kalman_logit": "Logit KF", "sigkf": "Signal KF",
             "kf_post": "Embedding KF", "none": "no stage"}.get(s, s)
    return f"{ps.LABEL.get(b, b)} + {'aug.' if t == 'aug' else 'clean'} + {stage}"


# ---------------------------------------------------------------- Fig. 1: placements
def fig_placements(out):
    fig, ax = plt.subplots(figsize=(ps.COL, 1.75))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.grid(False)
    BOX, EDGE, KF, KFE = "#EEF3F8", "#5A6B7B", "#FBE3CF", "#D55E00"

    def box(x, y, w, h, txt):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=BOX, ec=EDGE, lw=0.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.5, linespacing=1.0)

    def arrow(x1, y1, x2, y2, c=EDGE, ls="-", lw=0.7):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=6,
                                     color=c, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))

    def badge(x, y, txt, sub):
        ax.add_patch(Circle((x, y), 0.36, fc=KF, ec=KFE, lw=0.7, zorder=3))
        ax.text(x, y, txt, ha="center", va="center", fontsize=6.5, color=KFE, fontweight="bold", zorder=4)
        ax.text(x, y + 0.5, sub, ha="center", va="bottom", fontsize=5.6, color="#444444", style="italic",
                linespacing=0.95)

    y, h = 2.35, 0.9
    xs = [(0.0, 1.35, "window\n$x_t$"), (2.15, 1.55, "conv\ntrunk"), (4.5, 1.3, "global\npool"),
          (6.6, 1.2, "linear\nhead"), (8.65, 1.35, "class\nprobs.")]
    for x, w, t in xs:
        box(x, y, w, h, t)
    mids = []
    for (x1, w1, _), (x2, _, _) in zip(xs[:-1], xs[1:]):
        arrow(x1 + w1, y + h / 2, x2, y + h / 2)
        mids.append((x1 + w1 + x2) / 2)
    by = y + h + 0.55
    for m, (t, sub) in zip(mids, [("1", "samples"), ("2", "feature\ntime"), ("3", "across\nwindows"),
                                  ("4", "across\nwindows")]):
        ax.plot([m, m], [y + h / 2, by - 0.36], color=KFE, lw=0.6, ls=(0, (2, 1.5)))
        badge(m, by, t, sub)

    # across-window strip
    ty = 0.75
    ax.text(0.0, ty + 0.75, "3 and 4 carry the state $(\\hat z, P)$ over consecutive windows of one subject:",
            fontsize=5.8, color="#444444", va="center")
    cx = [1.3, 3.6, 5.9, 8.2]
    for i, c in enumerate(cx):
        ax.add_patch(FancyBboxPatch((c - 0.55, ty - 0.3), 1.1, 0.6, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=KF, ec=KFE, lw=0.6))
        ax.text(c, ty, ["$t-2$", "$t-1$", "$t$", "$t+1$"][i], ha="center", va="center", fontsize=6.2)
    for a, b in zip(cx[:-1], cx[1:]):
        arrow(a + 0.55, ty, b - 0.55, ty, c=KFE)
    ax.text(5.0, 0.0, "1 Signal KF   2 Feature KF   3 Embedding KF   4 Logit KF   (reset at subject boundaries)",
            ha="center", va="bottom", fontsize=5.6, color="#444444")
    ps.savefig(fig, os.path.join(out, "fig5_placements"))


# ---------------------------------------------------------------- Fig. 2: accuracy vs severity
def fig_grid(dsets, out, model="cnn"):
    names = list(dsets)
    fig, axes = plt.subplots(len(names), 4, figsize=(ps.TEXT, 1.12 * len(names) + 0.4), sharex=True)
    axes = np.atleast_2d(axes)
    for i, d in enumerate(names):
        agg = pd.read_csv(os.path.join(dsets[d], "analysis", "aggregate.csv"))
        agg = agg[agg.model == model]
        lo_row = 100.0
        for j, corr in enumerate(ps.CORRUPTIONS):
            ax = axes[i, j]
            for prep in GRID_PREPS:
                g = agg[agg.prep == prep]
                cl = g[g.corruption == "clean"]
                sub = g[g.corruption == corr].sort_values("level")
                x = [0] + list(sub.level)
                yv = np.r_[cl.accuracy, sub.accuracy] * 100
                lo = np.r_[cl.acc_lo, sub.acc_lo] * 100
                hi = np.r_[cl.acc_hi, sub.acc_hi] * 100
                lw, z = (1.3, 3) if prep == "none" else (1.0, 2)
                ax.plot(x, yv, marker="o", color=ps.PREP_COLOR[prep], lw=lw, ms=2.4, zorder=z,
                        ls="--" if prep == "none" else "-", label=ps.LABEL[prep])
                k = GRID_PREPS.index(prep)
                ax.errorbar(3 + (k - 2.5) * 0.06, yv[-1], yerr=[[yv[-1] - lo[-1]], [hi[-1] - yv[-1]]], fmt="none",
                            ecolor=ps.PREP_COLOR[prep], elinewidth=0.6, capsize=0, alpha=0.8, zorder=1)
                lo_row = min(lo_row, float(np.nanmin(yv)))
            ax.set_xticks([0, 1, 2, 3])
            ax.set_xticklabels(["clean", "1", "2", "3"])
            ax.set_xlim(-0.15, 3.25)
            if i == 0:
                ax.set_title(ps.LABEL[corr])
            if j == 0:
                ax.set_ylabel(f"{ps.LABEL[d]}\naccuracy (%)")
            else:
                ax.tick_params(labelleft=False)
        top = 100
        bottom = max(0, np.floor((lo_row - 5) / 10) * 10)
        for ax in axes[i]:
            ax.set_ylim(bottom, top)
    for ax in axes[-1]:
        ax.set_xlabel("severity level")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6, w_pad=0.5)
    ps.savefig(fig, os.path.join(out, "fig2_grid"))


# ---------------------------------------------------------------- held-out corruption
def _boot(v, draws=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(v, (draws, len(v))).mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fig_heldout(dsets, out, level=3):
    import glob
    from analysis.analyze_heldout import _level
    names = [d for d in dsets if glob.glob(os.path.join(dsets[d], "ho_seed*_subject.csv"))]
    if not names:
        return
    fig, axes = plt.subplots(len(names), 4, figsize=(ps.TEXT, 1.0 * len(names) + 0.45), sharey=True)
    axes = np.atleast_2d(axes)
    for i, d in enumerate(names):
        df = _level(pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(dsets[d], "ho_seed*_subject.csv"))]))
        ps_ = df.groupby(["variant", "corruption", "level", "subject"]).accuracy.mean().reset_index()
        for j, h in enumerate(ps.CORRUPTIONS):
            ax = axes[i, j]
            var = {"clean": "clean", "filter": HO_FILTER[h], "without": f"aug_wo_{h}", "with": "aug_all"}
            for k, (key, lab, col) in enumerate(HO_BARS):
                v = ps_[(ps_.variant == var[key]) & (ps_.corruption == h) & (ps_.level == level)].accuracy.values * 100
                m, lo, hi = _boot(v)
                ax.bar(k, m, width=0.72, color=col, label=lab)
                ax.errorbar(k, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="#222222", elinewidth=0.6)
            ax.set_xticks([])
            ax.set_ylim(0, 100)
            if i == 0:
                ax.set_title("held out: " + (ps.LABEL[h] if h == "awgn" else ps.LABEL[h].lower()))
            if j == 0:
                ax.set_ylabel(f"{ps.LABEL[d]}\naccuracy (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.5, w_pad=0.6)
    ps.savefig(fig, os.path.join(out, "fig3_heldout"))


def fig_invariance(dsets, out):
    from scipy.stats import spearmanr
    names = [d for d in dsets if os.path.exists(os.path.join(dsets[d], "analysis_heldout", "invariance.csv"))]
    if not names:
        return
    ncol = 2 if len(names) > 3 else len(names)
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ps.COL, 1.25 * nrow + 0.45), sharey=True, squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for k, (ax, d) in enumerate(zip(axes.flat, names)):
        inv = pd.read_csv(os.path.join(dsets[d], "analysis_heldout", "invariance.csv"))
        inv = inv[inv.corruption != "clean"]
        for h in ps.CORRUPTIONS:
            g = inv[inv.corruption == h]
            ax.scatter(g.cos_sim, g.accuracy * 100, s=3.5, color=FAULT_COLOR[h], alpha=0.75, lw=0,
                       label=ps.LABEL[h])
        rho = spearmanr(inv.cos_sim, inv.accuracy)[0]
        ax.set_title(f"{ps.LABEL[d]}, $\\rho$ = {rho:.2f}", fontsize=7)
        ax.grid(axis="x", visible=True)
        if k % ncol == 0:
            ax.set_ylabel("accuracy (%)")
    fig.supxlabel("cosine similarity between clean and corrupted embedding", fontsize=7, y=0.005)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), markerscale=2.5, handletextpad=0.1,
               columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.035, 1, 0.95), w_pad=0.4, h_pad=0.6)
    ps.savefig(fig, os.path.join(out, "fig4_invariance"))


# ---------------------------------------------------------------- Fig. 3: feature-space Kalman
def fig_feature_kalman(dsets, out, level=3):
    names = list(dsets)
    data = {d: pd.read_csv(os.path.join(dsets[d], "analysis_feature_kalman", "paired_vs_v0.csv")) for d in names}
    fig, axes = plt.subplots(1, 4, figsize=(ps.TEXT, 0.3 * len(KF_VARIANTS) + 0.75), sharey=True)
    off = np.linspace(-0.22, 0.22, len(names)) if len(names) > 1 else [0.0]
    for j, corr in enumerate(ps.CORRUPTIONS):
        ax = axes[j]
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.axvline(0, color="#333333", lw=0.6, zorder=1)
        for k, d in enumerate(names):
            r = data[d][(data[d].corruption == corr) & (data[d].level == level)].set_index("variant")
            for i, (v, _) in enumerate(KF_VARIANTS):
                if v not in r.index:
                    continue
                m, lo, hi, sig = r.loc[v, ["delta", "lo", "hi", "sig"]]
                yy = i + off[k]
                c = ps.DATASET_COLOR[d]
                ax.plot([lo * 100, hi * 100], [yy, yy], color=c, lw=0.9, solid_capstyle="butt", zorder=2)
                ax.plot(m * 100, yy, "o", ms=3.2, mec=c, mew=0.8, mfc=c if sig else "white", zorder=3)
        ax.set_title(ps.LABEL[corr])
        ax.set_xlabel("$\\Delta$ accuracy (pts)")
    axes[0].set_yticks(range(len(KF_VARIANTS)))
    axes[0].set_yticklabels([lab for _, lab in KF_VARIANTS])
    axes[0].set_ylim(len(KF_VARIANTS) - 0.5, -0.5)
    handles = [Line2D([], [], color=ps.DATASET_COLOR[d], marker="o", ms=3.2, lw=0.9, label=ps.LABEL[d])
               for d in names]
    handles += [Line2D([], [], color="#555555", marker="o", ms=3.2, lw=0, mfc="#555555", label="CI excludes 0"),
                Line2D([], [], color="#555555", marker="o", ms=3.2, lw=0, mfc="white", label="CI includes 0")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    ps.savefig(fig, os.path.join(out, "figS1_feature_kalman"))


# ---------------------------------------------------------------- Fig. 4: best Kalman vs best non-Kalman
def fig_best(dsets, out):
    names = list(dsets)
    conds = ["clean"] + ps.CORRUPTIONS + ["all_corrupted"]
    fig, ax = plt.subplots(figsize=(ps.COL, 2.15))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.axvline(0, color="#333333", lw=0.6)
    ax.axhspan(len(conds) - 1.5, len(conds) - 0.5, color="#F2F2F2", zorder=0, lw=0)
    off = np.linspace(-0.22, 0.22, len(names)) if len(names) > 1 else [0.0]
    handles = []
    for k, d in enumerate(names):
        b = pd.read_csv(os.path.join(dsets[d], "analysis_best", "best_vs_nonkalman.csv")).set_index("condition")
        c = ps.DATASET_COLOR[d]
        for i, cond in enumerate(conds):
            if cond not in b.index:
                continue
            m, lo, hi, sig = b.loc[cond, ["delta", "lo", "hi", "significant"]]
            ax.plot([lo, hi], [i + off[k], i + off[k]], color=c, lw=0.9, solid_capstyle="butt")
            ax.plot(m, i + off[k], "o", ms=3.2, mec=c, mew=0.8, mfc=c if sig else "white", zorder=3)
        nk = pretty_candidate(b.non_kalman.iloc[0])
        handles.append(Line2D([], [], color=c, marker="o", ms=3.2, lw=0.9, label=f"{ps.LABEL[d]}: {nk}"))
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([ps.LABEL[c] for c in conds])
    ax.set_ylim(len(conds) - 0.5, -1.1)
    ax.set_xlabel("best with KF $-$ best without KF (pts)")
    for x, ha, t in ((0.01, "left", "$\\leftarrow$ without KF better"), (0.99, "right", "with KF better $\\rightarrow$")):
        ax.text(x, 0.985, t, transform=ax.transAxes, ha=ha, va="top", fontsize=6, color="#555555")
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=6, ncol=1,
              title="selected pipeline (no Kalman stage)", title_fontsize=6, alignment="left")
    fig.tight_layout()
    ps.savefig(fig, os.path.join(out, "figS2_best_pipeline"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", default="report/paper/figures")
    ap.add_argument("--model", default="cnn")
    a = ap.parse_args()
    ps.use()
    dsets = find_datasets(a.roots)
    if not dsets:
        raise SystemExit("no dataset analysis outputs found under --roots")
    print("datasets:", ", ".join(dsets))
    fig_placements(a.out)
    fig_grid(dsets, a.out, a.model)
    fig_feature_kalman(dsets, a.out)
    fig_best(dsets, a.out)
    fig_heldout(dsets, a.out)
    fig_invariance(dsets, a.out)
    print("wrote figures to", a.out)


if __name__ == "__main__":
    main()
