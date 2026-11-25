"""Aggregate grid results: CIs, paired deltas vs no preprocessing, tables, figures.

Subject-level protocol: each test subject's metric is first averaged over seeds,
then 95% CIs come from a bootstrap over the 9 test subjects (as in robust_pipeline).
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kalmanhar import config as cfg
from kalmanhar.metrics import bootstrap_ci

RESULTS = cfg.OUT_DIR
OUT = os.path.join(RESULTS, "analysis")
PALETTE = {"none": "#555555", "butterworth": "#0072B2", "kalman_fixed": "#E69F00",
           "kalman_adaptive": "#D55E00", "wavelet": "#009E73"}
LABEL = {"none": "None", "butterworth": "Butterworth", "kalman_fixed": "Kalman (fixed)",
         "kalman_adaptive": "Kalman (adaptive)", "wavelet": "Wavelet",
         "rf": "Random Forest", "cnn": "1D-CNN", "cnn_lstm": "CNN-LSTM",
         "awgn": "Gaussian noise", "drift": "Baseline drift", "spikes": "Spikes",
         "dropout": "Missing samples", "clean": "Clean"}


def load():
    subj = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS, "grid_seed*_subject.csv")))])
    snr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS, "grid_seed*_snr.csv")))])
    cls = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS, "grid_seed*_class.csv")))])
    level = {(k, str(s)): i + 1 for k, ss in cfg.SEVERITIES.items() for i, s in enumerate(ss)}
    for df in (subj, snr, cls):
        df["severity"] = df["severity"].astype(str)
        df["level"] = [0 if k == "clean" else level[(k, s)] for k, s in zip(df.corruption, df.severity)]
    return subj, snr, cls


def aggregate(subj, snr):
    per_subject = (subj.groupby(["model", "prep", "corruption", "level", "severity", "subject"])
                   [["accuracy", "macro_f1"]].mean().reset_index())          # mean over seeds
    rows = []
    for key, g in per_subject.groupby(["model", "prep", "corruption", "level", "severity"]):
        a = bootstrap_ci(g.accuracy.values, 77)
        f = bootstrap_ci(g.macro_f1.values, 78)
        rows.append(dict(zip(("model", "prep", "corruption", "level", "severity"), key),
                         accuracy=a[0], acc_lo=a[1], acc_hi=a[2],
                         macro_f1=f[0], f1_lo=f[1], f1_hi=f[2], n_subjects=len(g)))
    agg = pd.DataFrame(rows)
    s = snr.groupby(["prep", "corruption", "level", "severity"]).signal_snr_db.mean().reset_index()
    seed_sd = (subj.groupby(["model", "prep", "corruption", "level", "seed"]).accuracy.mean()
               .groupby(["model", "prep", "corruption", "level"]).std().rename("acc_seed_sd").reset_index())
    agg = agg.merge(s, on=["prep", "corruption", "level", "severity"], how="left")
    return agg.merge(seed_sd, on=["model", "prep", "corruption", "level"], how="left"), per_subject


def paired(per_subject):
    base = per_subject[per_subject.prep == "none"].set_index(["model", "corruption", "level", "subject"])
    rows = []
    for (model, prep, corr, level), g in per_subject[per_subject.prep != "none"].groupby(
            ["model", "prep", "corruption", "level"]):
        b = base.loc[[(model, corr, level, s) for s in g.subject]]
        for metric in ("accuracy", "macro_f1"):
            d = g[metric].values - b[metric].values
            m, lo, hi = bootstrap_ci(d, 900 + len(d))
            rows.append(dict(model=model, prep=prep, corruption=corr, level=level, metric=metric,
                             mean_delta=m, ci_lo=lo, ci_hi=hi, significant=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def fig_accuracy(agg):
    corrs = ["awgn", "drift", "spikes", "dropout"]
    models = ["rf", "cnn", "cnn_lstm"]
    fig, axes = plt.subplots(3, 4, figsize=(14, 8.5), sharey="row")
    for i, model in enumerate(models):
        for j, corr in enumerate(corrs):
            ax = axes[i, j]
            for prep in cfg.PREPS:
                g = agg[(agg.model == model) & (agg.prep == prep)]
                clean = g[g.corruption == "clean"]
                sub = g[g.corruption == corr].sort_values("level")
                x = [0] + list(sub.level)
                y = list(clean.accuracy) + list(sub.accuracy)
                lo = list(clean.acc_lo) + list(sub.acc_lo)
                hi = list(clean.acc_hi) + list(sub.acc_hi)
                ax.plot(x, y, "-o", ms=3.5, lw=1.5, color=PALETTE[prep], label=LABEL[prep])
                ax.fill_between(x, lo, hi, color=PALETTE[prep], alpha=0.10, lw=0)
            ax.set_xticks([0, 1, 2, 3])
            ax.set_xticklabels(["clean", "mild", "moderate", "severe"], fontsize=8)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(LABEL[corr])
            if j == 0:
                ax.set_ylabel(f"{LABEL[model]}\nsubject-avg accuracy")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_accuracy_vs_severity.png"), dpi=200)
    fig.savefig(os.path.join(OUT, "fig_accuracy_vs_severity.pdf"))
    plt.close(fig)


def fig_delta_heatmap(pdelta):
    d = pdelta[pdelta.metric == "accuracy"].copy()
    short = {"awgn": "Noise", "drift": "Drift", "spikes": "Spike", "dropout": "Miss", "clean": "Clean"}
    d["cond"] = d.corruption.map(short) + " L" + d.level.astype(str)
    order = [f"{short[c]} L{l}" for c in ("awgn", "drift", "spikes", "dropout") for l in (1, 2, 3)] + ["Clean L0"]
    preps = [p for p in cfg.PREPS if p != "none"]
    fig, axes = plt.subplots(1, 3, figsize=(21, 4.2), sharey=True)
    vmax = max(0.05, float(np.abs(d.mean_delta).max()))
    for ax, model in zip(axes, ["rf", "cnn", "cnn_lstm"]):
        g = d[d.model == model].pivot(index="prep", columns="cond", values="mean_delta")
        sig = d[d.model == model].pivot(index="prep", columns="cond", values="significant")
        g, sig = g.reindex(index=preps, columns=order), sig.reindex(index=preps, columns=order)
        im = ax.imshow(g.values * 100, cmap="RdBu", vmin=-vmax * 100, vmax=vmax * 100, aspect="auto")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(preps)))
        ax.set_yticklabels([LABEL[p] for p in preps])
        ax.set_title(LABEL[model])
        for r in range(len(preps)):
            for c in range(len(order)):
                v = g.values[r, c]
                if np.isfinite(v):
                    ax.text(c, r, f"{v*100:+.1f}" + ("*" if sig.values[r, c] else ""), ha="center",
                            va="center", fontsize=7.5)
    fig.colorbar(im, ax=axes, shrink=0.85, label="Accuracy change vs no preprocessing (points)")
    fig.savefig(os.path.join(OUT, "fig_delta_heatmap.png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_delta_heatmap.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_snr_vs_acc(agg):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    d = agg[agg.corruption != "clean"]
    for ax, model in zip(axes, ["rf", "cnn", "cnn_lstm"]):
        for prep in cfg.PREPS:
            g = d[(d.model == model) & (d.prep == prep)]
            ax.scatter(g.signal_snr_db, g.accuracy, s=22, color=PALETTE[prep], label=LABEL[prep], alpha=0.85)
        ax.set_xlabel("Signal SNR after preprocessing (dB)")
        ax.set_title(LABEL[model])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Subject-avg accuracy")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_snr_vs_accuracy.png"), dpi=200)
    fig.savefig(os.path.join(OUT, "fig_snr_vs_accuracy.pdf"))
    plt.close(fig)


def tables(agg):
    """Severe-level (L3) and clean accuracy tables as CSV + LaTeX."""
    sel = agg[(agg.level == 3) | (agg.level == 0)].copy()
    sel["cell"] = [f"{a*100:.1f}" for a in sel.accuracy]
    sel["col"] = [c if c == "clean" else f"{c}_L3" for c in sel.corruption]
    wide = sel.pivot_table(index=["model", "prep"], columns="col", values="accuracy", aggfunc="first") * 100
    cols = [c for c in ("clean", "awgn_L3", "drift_L3", "spikes_L3", "dropout_L3") if c in wide.columns]
    wide = wide[cols].reindex(pd.MultiIndex.from_product([["rf", "cnn", "cnn_lstm"], cfg.PREPS]))
    wide.round(1).to_csv(os.path.join(OUT, "table_severe_accuracy.csv"))
    with open(os.path.join(OUT, "table_severe_accuracy.tex"), "w") as f:
        f.write("\\begin{tabular}{ll" + "r" * len(cols) + "}\n\\toprule\nModel & Preprocessing & "
                + " & ".join(LABEL.get(c.split("_")[0], c) + ("" if c == "clean" else " (severe)") for c in cols)
                + " \\\\\n\\midrule\n")
        for (model, prep), row in wide.iterrows():
            best = wide.xs(model, level=0).max()
            cells = [(f"\\textbf{{{v:.1f}}}" if abs(v - best[c]) < 1e-9 else f"{v:.1f}")
                     for c, v in zip(cols, row.values)]
            f.write(f"{LABEL[model]} & {LABEL[prep]} & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return wide


def main(results_dir=None):
    global RESULTS, OUT
    if results_dir:
        RESULTS, OUT = results_dir, os.path.join(results_dir, "analysis")
    os.makedirs(OUT, exist_ok=True)
    subj, snr, cls = load()
    print(f"loaded seeds={sorted(subj.seed.unique())} rows={len(subj)}")
    agg, per_subject = aggregate(subj, snr)
    agg.to_csv(os.path.join(OUT, "aggregate.csv"), index=False)
    pdelta = paired(per_subject)
    pdelta.to_csv(os.path.join(OUT, "paired_vs_none.csv"), index=False)
    (cls.groupby(["model", "prep", "corruption", "level", "class_name"]).accuracy.mean()
        .reset_index().to_csv(os.path.join(OUT, "per_class.csv"), index=False))
    wide = tables(agg)
    fig_accuracy(agg)
    fig_delta_heatmap(pdelta)
    fig_snr_vs_acc(agg)
    print(wide.round(1).to_string())
    sig = pdelta[(pdelta.metric == "accuracy") & pdelta.significant]
    print(f"\nsignificant paired changes (95% bootstrap CI excludes 0): {len(sig)} of "
          f"{(pdelta.metric == 'accuracy').sum()}; helps={int((sig.mean_delta > 0).sum())} hurts={int((sig.mean_delta < 0).sum())}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
