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

from analysis import plot_style as ps
from kalmanhar import config as cfg
from kalmanhar.metrics import bh_fdr, bootstrap_ci, bootstrap_test

RESULTS = cfg.OUT_DIR
OUT = os.path.join(RESULTS, "analysis")
PALETTE = ps.PREP_COLOR
PREPS_USED = list(cfg.PREPS)          # set in main() to the preprocessing steps present in the results
LABEL = ps.LABEL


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
            p = bootstrap_test(d, 900 + len(d))["p"]
            rows.append(dict(model=model, prep=prep, corruption=corr, level=level, metric=metric,
                             mean_delta=m, ci_lo=lo, ci_hi=hi, significant=bool(lo > 0 or hi < 0), p_value=p))
    out = pd.DataFrame(rows)
    out["q_value"], out["significant_fdr"] = np.nan, False
    for _, idx in out.groupby("metric").groups.items():          # Benjamini-Hochberg within each metric
        qv, rej = bh_fdr(out.loc[idx, "p_value"].values)
        out.loc[idx, "q_value"], out.loc[idx, "significant_fdr"] = qv, rej
    return out


def fig_accuracy(agg):
    corrs = ["awgn", "drift", "spikes", "dropout"]
    models = ["rf", "cnn", "cnn_lstm"]
    ps.use()
    fig, axes = plt.subplots(3, 4, figsize=(ps.TEXT, 4.6), sharey="row")
    for i, model in enumerate(models):
        for j, corr in enumerate(corrs):
            ax = axes[i, j]
            for prep in PREPS_USED:
                g = agg[(agg.model == model) & (agg.prep == prep)]
                clean = g[g.corruption == "clean"]
                sub = g[g.corruption == corr].sort_values("level")
                x = [0] + list(sub.level)
                y = np.r_[clean.accuracy, sub.accuracy] * 100
                lo = np.r_[clean.acc_lo, sub.acc_lo] * 100
                hi = np.r_[clean.acc_hi, sub.acc_hi] * 100
                ax.plot(x, y, marker="o", ms=2.4, lw=1.3 if prep == "none" else 1.0, color=PALETTE[prep],
                        ls="--" if prep == "none" else "-", label=LABEL[prep])
                k = PREPS_USED.index(prep)
                ax.errorbar(3 + (k - (len(PREPS_USED) - 1) / 2) * 0.03, y[-1], yerr=[[y[-1] - lo[-1]], [hi[-1] - y[-1]]], fmt="none",
                            ecolor=PALETTE[prep], elinewidth=0.6, alpha=0.8)
            ax.set_xticks([0, 1, 2, 3])
            ax.set_xticklabels(["clean", "1", "2", "3"])
            ax.set_xlim(-0.15, 3.25)
            if i == 0:
                ax.set_title(LABEL[corr])
            if j == 0:
                ax.set_ylabel(f"{LABEL[model]}\naccuracy (%)")
            if i == 2:
                ax.set_xlabel("severity level")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(6, len(h)), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.025 * (1 + len(h) // 6)))
    ps.savefig(fig, os.path.join(OUT, "fig_accuracy_vs_severity"))


def fig_delta_heatmap(pdelta):
    d = pdelta[pdelta.metric == "accuracy"].copy()
    short = {"awgn": "Noise", "drift": "Drift", "spikes": "Spike", "dropout": "Miss", "clean": "Clean"}
    d["cond"] = d.corruption.map(short) + " L" + d.level.astype(str)
    order = [f"{short[c]} L{l}" for c in ("awgn", "drift", "spikes", "dropout") for l in (1, 2, 3)] + ["Clean L0"]
    preps = [p for p in PREPS_USED if p != "none"]
    ps.use()
    fig, axes = plt.subplots(3, 1, figsize=(ps.TEXT, 1.0 + 0.75 * len(preps)), sharex=True)
    vmax = max(0.05, float(np.abs(d.mean_delta).max()))
    for ax, model in zip(axes, ["rf", "cnn", "cnn_lstm"]):
        g = d[d.model == model].pivot(index="prep", columns="cond", values="mean_delta")
        sig = d[d.model == model].pivot(index="prep", columns="cond", values="significant")
        g, sig = g.reindex(index=preps, columns=order), sig.reindex(index=preps, columns=order)
        ax.grid(False)
        im = ax.imshow(g.values * 100, cmap=ps.DIVERGING, norm=ps.delta_norm(vmax * 100), aspect="auto")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right")
        ax.set_yticks(range(len(preps)))
        ax.set_yticklabels([LABEL[p] for p in preps])
        ax.set_title(LABEL[model], loc="left")
        for r in range(len(preps)):
            for c in range(len(order)):
                v = g.values[r, c]
                if np.isfinite(v):
                    ax.text(c, r, f"{v*100:+.1f}" + ("*" if sig.values[r, c] else ""), ha="center",
                            va="center", fontsize=6, color="white" if abs(v) > 0.6 * vmax else "#222222")
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01, label="$\\Delta$ vs none (pts); * CI excl. 0")
    ps.savefig(fig, os.path.join(OUT, "fig_delta_heatmap"))


def fig_snr_vs_acc(agg):
    ps.use()
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT, 2.1), sharey=True)
    d = agg[agg.corruption != "clean"]
    for ax, model in zip(axes, ["rf", "cnn", "cnn_lstm"]):
        for prep in PREPS_USED:
            g = d[(d.model == model) & (d.prep == prep)]
            ax.scatter(g.signal_snr_db, g.accuracy * 100, s=6, lw=0, color=PALETTE[prep], label=LABEL[prep], alpha=0.85)
        ax.set_xlabel("signal SNR after preprocessing (dB)")
        ax.set_title(LABEL[model])
        ax.grid(axis="x", visible=True)
    axes[0].set_ylabel("accuracy (%)")
    axes[0].legend(markerscale=1.5, fontsize=5, ncol=2)
    fig.tight_layout()
    ps.savefig(fig, os.path.join(OUT, "fig_snr_vs_accuracy"))


def tables(agg):
    """Severe-level (L3) and clean accuracy tables as CSV + LaTeX."""
    sel = agg[(agg.level == 3) | (agg.level == 0)].copy()
    sel["cell"] = [f"{a*100:.1f}" for a in sel.accuracy]
    sel["col"] = [c if c == "clean" else f"{c}_L3" for c in sel.corruption]
    wide = sel.pivot_table(index=["model", "prep"], columns="col", values="accuracy", aggfunc="first") * 100
    cols = [c for c in ("clean", "awgn_L3", "drift_L3", "spikes_L3", "dropout_L3") if c in wide.columns]
    wide = wide[cols].reindex(pd.MultiIndex.from_product([["rf", "cnn", "cnn_lstm"], PREPS_USED]))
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
    global RESULTS, OUT, PREPS_USED
    if results_dir:
        RESULTS, OUT = results_dir, os.path.join(results_dir, "analysis")
    os.makedirs(OUT, exist_ok=True)
    subj, snr, cls = load()
    PREPS_USED = [p for p in cfg.PREPS if p in set(subj.prep)]
    print(f"loaded seeds={sorted(subj.seed.unique())} rows={len(subj)} preps={PREPS_USED}")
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
    fdr = pdelta[(pdelta.metric == "accuracy") & pdelta.significant_fdr]
    print(f"after Benjamini-Hochberg (FDR 5%): {len(fdr)} significant; helps={int((fdr.mean_delta > 0).sum())} "
          f"hurts={int((fdr.mean_delta < 0).sum())}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
