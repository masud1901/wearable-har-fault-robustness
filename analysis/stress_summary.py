"""Numbers and figures of the stress-test paper (report/paper_stress), from the result files only.

    python3 -m analysis.stress_summary

The performance measure is macro F1 per test subject (over the activities that subject performed), averaged over
subjects; accuracy is kept for the clean baselines.

Collapse point: per seed, the first severity where that F1 is 10 points below that seed's clean F1, linearly interpolated between levels (as analyze_breakdown.breakdown_point); the median over seeds is reported, with "never" ranked beyond the last
level, then converted to physical units and, for noise, drift and spikes, to a signal-to-fault power ratio (unit
signal power per normalised channel; higher = collapses with less fault power = more harmful).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from analysis import plot_style as ps
from experiments.run_breakdown import GRIDS
from kalmanhar import data as D, datasets as DS

DATASETS = ["uci_har", "motionsense", "wisdm", "pamap2"]
FAULTS = ["awgn", "drift", "spikes", "dropout"]
MODELS = ["resnet", "inception", "deepconvlstm", "rf"]
DEEP = MODELS[:3]
NAME = {"resnet": "ResNet", "inception": "InceptionTime", "deepconvlstm": "DeepConvLSTM", "rf": "Random Forest"}
# categorical slots checked with the dataviz validator (all pairs pass; two are low contrast, so markers differ too)
STYLE = {"resnet": ("#2a78d6", "o"), "inception": ("#008300", "s"), "deepconvlstm": ("#e87ba4", "^"),
         "rf": ("#eda100", "D")}
CLASSES = {"uci_har": D.CLASSES, "motionsense": DS.MOTIONSENSE_CLASSES, "wisdm": DS.WISDM_CLASSES,
           "pamap2": DS.PAMAP2_CLASSES}


def physical(fault, pos):
    """Severity position (1..9, interpolated) -> (value in the fault's unit, signal-to-fault dB or NaN)."""
    g, x = np.array(GRIDS[fault], float), np.arange(1, 10)
    if fault == "awgn":
        v = np.interp(pos, x, g)
        return v, v
    if fault == "drift":
        v = np.interp(pos, x, g)
        return v, -20 * np.log10(v / np.sqrt(2))
    if fault == "spikes":
        rate, mag = np.interp(pos, x, g[:, 0]), np.interp(pos, x, g[:, 1])
        return 100 * rate, -10 * np.log10(rate * mag ** 2)
    return 100 * np.interp(pos, x, g), np.nan


def subject_f1(results):
    """Macro F1 of every run, condition and test subject, over the activities that the subject performed."""
    rows = []
    for ds in DATASETS:
        for path in sorted(glob.glob(os.path.join(results, ds, "preds_seed*.npz"))):
            z = np.load(path)
            seed, model = os.path.basename(path)[len("preds_seed"):-len(".npz")].split("_", 1)
            y, subject = z["y"], z["subject"]
            cond = [str(c).split("|") for c in z["cond"]]
            masks = {int(s): subject == s for s in np.unique(subject)}
            for key in (k for k in z.files if "__" in k):
                pred = z[key]
                for ci, (fault, level, _) in enumerate(cond):
                    for sid, m in masks.items():
                        f1 = f1_score(y[m], pred[ci][m], labels=np.unique(y[m]), average="macro", zero_division=0)
                        rows.append(dict(dataset=ds, model=model, regime=key.split("__")[1], seed=int(seed),
                                         fault=fault, sev_idx=int(level), subject=sid, f1=f1))
    return pd.DataFrame(rows)


def load(results):
    """-> (one row per run, condition and subject; subject-averaged macro F1 curves)."""
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(results, "*", "bd_seed*.csv"))], ignore_index=True)
    keys = ["dataset", "model", "regime", "seed", "fault", "sev_idx", "subject"]
    n = len(df)
    df = df.merge(subject_f1(results), on=keys, validate="one_to_one")
    assert len(df) == n, "every result row needs its predictions"
    curves = df.groupby(keys[:-1]).f1.mean()
    return df, curves


def collapse_table(curves, points=10):
    """Macro-F1 percentage-point drop used as collapse threshold (10 by default; 5 and 20 for sensitivity checks)."""
    rows = []
    keys = curves.reset_index()[["dataset", "model", "regime", "seed"]].drop_duplicates()
    for ds, m, r, s in keys.itertuples(index=False):
        c = curves.loc[(ds, m, r, s)]
        clean = c.loc["clean"].iloc[0]
        for f in FAULTS:
            acc = c.loc[f].reindex(range(1, 10)).values
            target = clean - points / 100
            p, prev = np.nan, clean
            for level, a in enumerate(acc, start=1):
                if a <= target:
                    p = level - 1 + (prev - target) / max(prev - a, 1e-9)
                    break
                prev = a
            rows.append(dict(dataset=ds, model=m, regime=r, seed=s, fault=f, clean=clean,
                             pos=10.0 if np.isnan(p) else p))
    per_seed = pd.DataFrame(rows)
    out = []
    for (ds, m, r, f), g in per_seed.groupby(["dataset", "model", "regime", "fault"]):
        pos = float(g.pos.median())
        bound = "never" if pos > 9 else ("below_first" if pos < 1 else "")
        value, db = physical(f, min(max(pos, 1), 9))
        out.append(dict(dataset=ds, model=m, regime=r, fault=f, pos=pos, value=value, db=db, bound=bound,
                        seeds=len(g), seeds_never=int((g.pos > 9).sum()), seeds_below_first=int((g.pos < 1).sum()),
                        pos_min=g.pos.min(), pos_max=g.pos.max()))
    return pd.DataFrame(out)


def prediction_shares(results):
    """Share of test windows given each class, per dataset, model, seed, regime, fault, at the extreme level."""
    rows = []
    for ds in DATASETS:
        for path in sorted(glob.glob(os.path.join(results, ds, "preds_seed*.npz"))):
            z = np.load(path)
            seed = int(path.split("preds_seed")[1].split("_")[0])
            model = path.split(f"preds_seed{seed}_")[1][:-4]
            cond = [str(c).split("|") for c in z["cond"]]
            for ci, (fault, idx, _) in enumerate(cond):
                if fault != "clean" and int(idx) != 9:
                    continue
                for key in (k for k in z.files if "__" in k):
                    share = np.bincount(z[key][ci].astype(int), minlength=len(CLASSES[ds])) / len(z["y"])
                    for k, name in enumerate(CLASSES[ds]):
                        rows.append(dict(dataset=ds, model=model, seed=seed, regime=key.split("__")[1],
                                         fault=fault, cls=name, share=share[k]))
    return pd.DataFrame(rows)


def fig_curves(curves, out):
    fig, axes = ps.plt.subplots(4, 4, figsize=(ps.TEXT, 5.6), sharey=True, sharex=True)
    for i, ds in enumerate(DATASETS):
        for j, f in enumerate(FAULTS):
            ax = axes[i, j]
            for m in MODELS:
                c = curves.loc[ds, m, "clean"]
                y = c.loc[:, f].unstack("sev_idx")
                y.insert(0, 0, c.loc[:, "clean"].droplevel("sev_idx"))
                col, mk = STYLE[m]
                ax.plot(range(10), 100 * y.mean(axis=0).values, color=col, marker=mk, ms=2.6, lw=1.1, label=NAME[m])
            if i == 0:
                ax.set_title(ps.LABEL[f])
            if j == 0:
                ax.set_ylabel(f"{ps.LABEL[ds]}\nmacro F1 (%)")
            ax.set_xticks([0, 3, 6, 9], ["clean", "3", "6", "9"])
            ax.set_ylim(0, 100)
    for ax in axes[-1]:
        ax.set_xlabel("severity level")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.5, w_pad=0.5)
    ps.savefig(fig, os.path.join(out, "fig_curves"))


def fig_collapse(col, out):
    faults = ["drift", "awgn", "spikes"]
    fig, axes = ps.plt.subplots(2, 4, figsize=(ps.TEXT, 2.9), sharex=True, sharey=True)
    for i, regime in enumerate(["clean", "aug"]):
        for j, ds in enumerate(DATASETS):
            ax = axes[i, j]
            for k, m in enumerate(MODELS):
                col_m, mk = STYLE[m]
                g = col[(col.dataset == ds) & (col.regime == regime) & (col.model == m)].set_index("fault")
                ax.plot([g.db[f] for f in faults], np.arange(3) + (k - 1.5) * 0.16, ls="none", marker=mk, ms=4.5,
                        color=col_m, label=NAME[m])
                for y_, f in enumerate(faults):                 # hollow: never collapsed, so the value is a bound
                    if g.bound[f] == "never":
                        ax.plot(g.db[f], y_ + (k - 1.5) * 0.16, marker=mk, ms=4.5, mfc="white", mec=col_m, ls="none")
            ax.set_yticks(range(3), [ps.LABEL[f] for f in faults])
            ax.grid(True, axis="x")
            ax.axvline(0, color="#999999", lw=0.6)
            if i == 0:
                ax.set_title(ps.LABEL[ds])
            if j == 0:
                ax.annotate("clean training" if regime == "clean" else "augmented training", (-0.62, 0.5),
                            xycoords="axes fraction", rotation=90, va="center", ha="center")
    axes[0, 0].invert_yaxis()
    for ax in axes[-1]:
        ax.set_xlabel("signal / fault power (dB)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    lab_h = dict(zip(lab, h))
    fig.legend(lab_h.values(), lab_h.keys(), loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0.02, 0, 1, 0.92), w_pad=0.6)
    ps.savefig(fig, os.path.join(out, "fig_collapse"))


def write(out, name, cols, head, rows):
    with open(os.path.join(out, name + ".tex"), "w") as f:
        f.write("% generated by analysis/stress_summary.py; do not edit\n")
        f.write(f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n")
        for r in rows:
            f.write("\\midrule\n" if r is None else " & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def latex_tables(df, curves, col, shares, why_csv, out):
    os.makedirs(out, exist_ok=True)
    lab = lambda ds: ps.LABEL[ds]
    short = {"resnet": "ResNet", "inception": "Incept.", "deepconvlstm": "DCLSTM", "rf": "RF"}

    g = GRIDS
    write(out, "faults", "lrrrr", "Level & Noise (dB) & Drift (amp.) & Spikes (\\%, mag.) & Missing (\\%)",
          [[str(i + 1), f"{g['awgn'][i]:g}", f"{g['drift'][i]:g}", f"{100 * g['spikes'][i][0]:g}, {g['spikes'][i][1]:g}",
            f"{100 * g['dropout'][i]:g}"] for i in range(9)])

    f1 = 100 * curves.xs("clean", level="fault").groupby(["dataset", "regime", "model"]).mean()
    acc = 100 * (df[df.fault == "clean"].groupby(["dataset", "regime", "model", "seed"]).accuracy.mean()
                 .groupby(["dataset", "regime", "model"]).mean())
    rows = []
    for measure, table in (("F1", f1), ("Acc.", acc)):
        for regime in ("clean", "aug"):
            name = f"{measure}, " + ("clean" if regime == "clean" else "augm.")
            rows += [[name if ds == DATASETS[0] else "", lab(ds)] + [f"{table[(ds, regime, m)]:.1f}" for m in MODELS]
                     for ds in DATASETS] + [None]
    write(out, "clean", "llrrrr", "Measure, training & Dataset & " + " & ".join(short[m] for m in MODELS), rows[:-1])

    c = col[col.regime == "clean"].set_index(["dataset", "model", "fault"])
    rows = []
    for ds in DATASETS:
        for m in MODELS:
            r = [lab(ds) if m == MODELS[0] else "", short[m]]
            for f in ("awgn", "drift", "spikes", "dropout"):
                v = c.loc[(ds, m, f)]
                r.append("never" if v.bound == "never" else
                         f"{v.value:.1f}" if f in ("awgn", "spikes") else f"{v.value:.2f}" if f == "drift" else
                         f"{v.value:.0f}")
            rows.append(r)
        if ds != DATASETS[-1]:
            rows.append(None)
    write(out, "collapse", "llrrrr", "Dataset & Model & Noise (dB) & Drift (amp.) & Spikes (\\%) & Missing (\\%)", rows)

    mean_f = 100 * curves[curves.index.get_level_values("fault") != "clean"].groupby(
        ["dataset", "regime", "fault", "model"]).mean()
    rows = []
    for ds in DATASETS:
        for f in FAULTS:
            v = [mean_f[(ds, "clean", f, m)] for m in MODELS]
            rows.append([lab(ds) if f == FAULTS[0] else "", ps.LABEL[f]] +
                        [f"\\textbf{{{x:.1f}}}" if x == max(v) else f"{x:.1f}" for x in v])
        if ds != DATASETS[-1]:
            rows.append(None)
    write(out, "absolute", "llrrrr", "Dataset & Fault & " + " & ".join(short[m] for m in MODELS), rows)

    sh = shares[shares.regime == "clean"]
    rows = []
    for ds in DATASETS:
        g = sh[sh.dataset == ds]
        mean = g.groupby(["fault", "cls"]).share.mean()
        for f in FAULTS:
            x = g[g.fault == f]
            top = mean[f].idxmax()
            tops = x.loc[x.groupby(["model", "seed"]).share.idxmax(), "cls"]
            rows.append([lab(ds) if f == FAULTS[0] else "", ps.LABEL[f], top.replace("_", " "),
                         f"{100 * mean['clean'][top]:.0f}", f"{100 * mean[f][top]:.0f}",
                         f"{int((tops == top).sum())}/{len(tops)}"])
        if ds != DATASETS[-1]:
            rows.append(None)
    write(out, "classes", "lllrrr", "Dataset & Fault & Top class & Clean (\\%) & Fault (\\%) & Runs", rows)

    d = pd.read_csv(why_csv)                                     # share of every class in every model-seed run
    d = d[d.variant.isin(["fault", "fault only"]) & (d.fault != "clean") & (d.fault != "dropout")]

    def cell(g):
        """The class with the largest mean share, that share, and the runs in which it is the top class."""
        mean = g.groupby("cls").share.mean()
        top = mean.idxmax()
        tops = g.loc[g.groupby(["model", "seed"]).share.idxmax(), "cls"]
        name = top.replace("walking_downstairs", "walk down").replace("walking_down", "walk down").replace("_", " ")
        return f"{name} {100 * mean[top]:.0f} ({int((tops == top).sum())}/{len(tops)})"
    rows = []
    for ds in ("wisdm", "motionsense", "uci_har"):
        for f in ("awgn", "drift", "spikes"):
            x = d[(d.dataset == ds) & (d.fault == f)]
            rows.append([lab(ds) if f == "awgn" else "", ps.LABEL[f], cell(x[x.variant == "fault"]),
                         cell(x[x.variant == "fault only"])])
        if ds != "uci_har":
            rows.append(None)
    write(out, "fault_only", "llll", "Dataset & Fault & Activity + fault & Fault alone", rows)


def sensitivity(curves):
    print("\nTHRESHOLD SENSITIVITY, clean training (16 dataset-model pairs; 12 deep, 4 forest)")
    for points in (5, 10, 20):
        c = collapse_table(curves, points)
        d = c[(c.regime == "clean") & (c.fault != "dropout")].pivot_table(index=["dataset", "model"], columns="fault",
                                                                           values="db")
        deep = d[d.index.get_level_values("model") != "rf"]
        top = deep[["awgn", "drift", "spikes"]].idxmax(axis=1).groupby(level="dataset").agg(
            lambda x: ", ".join(f"{k} {v}" for k, v in x.value_counts().items()))
        pos = c[c.regime == "clean"].pivot_table(index=["dataset", "fault"], columns="model", values="pos")
        first = (pos["rf"] < pos[DEEP].min(axis=1)).groupby(level="fault").sum()
        print(f" {points:2d} points: spikes least harmful per power in {((d.spikes < d.awgn) & (d.spikes < d.drift)).sum()}/16;"
              f" forest worst fault noise in {int((d.xs('rf', level='model').idxmax(axis=1) == 'awgn').sum())}/4;"
              f" forest collapses first (datasets of 4): {first.to_dict()}")
        print("    deep models' worst fault:", top.to_dict())


def report(df, curves, col, shares):
    pct = (100 * curves).round(1)
    clean = pct.xs("clean", level="fault").groupby(["dataset", "regime", "model"]).mean()
    print("CLEAN MACRO F1 (%)\n", clean.unstack("model")[MODELS].round(1).to_string())
    c = col.copy()
    c["txt"] = [("never" if r.bound == "never" else f"{r.value:.2g}{'*' if r.bound else ''}") for r in c.itertuples()]
    print("\nCOLLAPSE POINT in fault units (awgn SNR dB, drift amplitude, spikes rate %, dropout %)")
    print(c.pivot_table(index=["regime", "dataset", "model"], columns="fault", values="txt", aggfunc="first")
          .to_string())
    print("\nCOLLAPSE signal-to-fault dB")
    print(c.pivot_table(index=["regime", "dataset", "model"], columns="fault", values="db").round(1).to_string())
    print("\nseeds never collapsing / collapsing below level 1:", col.seeds_never.sum(), col.seeds_below_first.sum())

    print("\nFOREST vs DEEP, clean training: dataset-fault cases (of 4 datasets) where the forest ...")
    for f in FAULTS:
        rel = absol = 0
        for ds in DATASETS:
            g = col[(col.dataset == ds) & (col.regime == "clean") & (col.fault == f)].set_index("model")
            rel += all(g.pos["rf"] < g.pos[m] for m in DEEP)
        print(f"  {f:8s} collapses before every deep model (own baseline): {rel}/4")
    mean_f = (curves[curves.index.get_level_values("fault") != "clean"]
              .groupby(["dataset", "regime", "fault", "model"]).mean() * 100)
    print("\nABSOLUTE macro F1 averaged over the nine levels (%), clean training")
    print(mean_f.xs("clean", level="regime").unstack("model")[MODELS].round(1).to_string())
    print("\nABSOLUTE macro F1 averaged over the nine levels (%), augmented training")
    print(mean_f.xs("aug", level="regime").unstack("model")[MODELS].round(1).to_string())

    print("\nFAVOURED CLASS at level 9, clean training: mean share over model-seed runs; runs agreeing on the top")
    for (ds, f), g in shares[shares.regime == "clean"].groupby(["dataset", "fault"], sort=False):
        mean = g.groupby("cls").share.mean()
        tops = g.loc[g.groupby(["model", "seed"]).share.idxmax(), "cls"]
        print(f"  {ds:11s} {f:7s} {mean.idxmax():18s} {mean.max():5.0%}   top in {int((tops == mean.idxmax()).sum())}"
              f"/{len(tops)} runs")


def main(results, figures, tables, latex):
    ps.use()
    os.makedirs(figures, exist_ok=True)
    os.makedirs(tables, exist_ok=True)
    df, curves = load(results)
    col, shares = collapse_table(curves), prediction_shares(results)
    col.round(3).to_csv(os.path.join(tables, "collapse.csv"), index=False)
    shares.groupby(["dataset", "regime", "fault", "cls"]).share.mean().round(4).to_csv(
        os.path.join(tables, "class_shares_level9.csv"))
    latex_tables(df, curves, col, shares, os.path.join(os.path.dirname(results), "why_class", "why_class_shares.csv"), latex)
    fig_curves(curves, figures)
    fig_collapse(col, figures)
    report(df, curves, col, shares)
    sensitivity(curves)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_kaggle/chain/stress/results_stress")
    ap.add_argument("--figures", default="report/paper_stress/figures")
    ap.add_argument("--tables", default="results_kaggle/chain/stress/summary")
    ap.add_argument("--latex", default="results_kaggle/chain/stress/summary/latex")   # copy into main.tex by hand
    a = ap.parse_args()
    main(a.results_dir, a.figures, a.tables, a.latex)
