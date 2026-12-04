"""Breakdown points and label free warning from experiments/run_breakdown.py (exploratory).

Definitions (fixed before looking at results):
  broken     a batch (one subject, one condition) whose accuracy is >= 10 points below that subject's clean accuracy
  harmless   a batch whose accuracy drop is < 2 points
  breakdown  the severity position (0 = clean, 1..9 = mild to extreme) where the subject averaged accuracy first
  point      falls 10 points below clean, linearly interpolated between positions
  alarm      score above the 95th percentile of the score on single-subject bootstrap batches of clean validation
             windows (see kalmanhar/warn.py; disagreement: random batches of clean TEST windows, a known weakness);
             alarm point = first position where half of the batches alarm
  lead       breakdown point - alarm point (positive: the alarm comes first)

Writes <results>/analysis/{breakpoints,auroc,alarms,real_subjects}.csv and two figures.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis import plot_style as ps

DETECTORS = ["msp", "atc", "mahal", "frechet", "disagree", "oracle"]
DEPLOYABLE = ["msp", "atc", "mahal", "frechet", "disagree"]
FAULTS = ["awgn", "drift", "spikes", "dropout"]
KEYS = ["dataset", "model", "regime", "seed"]


def load(results):
    frames, refs = [], {}
    for ds_dir in sorted(glob.glob(os.path.join(results, "*"))):
        if not os.path.isdir(ds_dir) or os.path.basename(ds_dir) == "analysis":
            continue
        for f in sorted(glob.glob(os.path.join(ds_dir, "bd_seed*.csv"))):
            frames.append(pd.read_csv(f))
        for f in glob.glob(os.path.join(ds_dir, "refs_seed*.json")):
            seed = int(re.search(r"refs_seed(\d+)", os.path.basename(f)).group(1))
            # one file per (seed, model) job, or one per seed in older runs
            refs.setdefault((os.path.basename(ds_dir), seed), {}).update(json.load(open(f)))
    if not frames:
        raise SystemExit(f"no bd_seed*.csv under {results}")
    df = pd.concat(frames, ignore_index=True)
    for c in DETECTORS[:4] + ["oracle"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, refs


def add_disagreement(df, results):
    """Fraction of windows on which the seed's prediction differs from the next seed's (same model and regime)."""
    df["disagree"] = np.nan
    thr = {}
    for ds_dir in sorted(glob.glob(os.path.join(results, "*"))):
        ds = os.path.basename(ds_dir)
        by_seed = {}                                      # seed -> {"model__regime": predictions}, plus meta
        for f in sorted(glob.glob(os.path.join(ds_dir, "preds_seed*.npz"))):
            z = np.load(f)
            seed = int(re.search(r"preds_seed(\d+)", os.path.basename(f)).group(1))
            by_seed.setdefault(seed, {}).update({k: z[k] for k in z.files})
        for key in sorted({k for d_ in by_seed.values() for k in d_ if "__" in k}):
            seeds = sorted(s for s in by_seed if key in by_seed[s])
            if len(seeds) < 2:
                continue
            P = [by_seed[s] for s in seeds]
            subj, conds = P[0]["subject"], [str(c) for c in P[0]["cond"]]
            model, regime = key.split("__")
            for i, sd in enumerate(seeds):
                other = P[(i + 1) % len(P)][key]
                d = (P[i][key] != other)                                         # (cond, windows)
                rng = np.random.default_rng(sd)
                clean = d[0].astype(float)
                b = int(np.median([np.sum(subj == s) for s in np.unique(subj)]))
                thr[(ds, model, regime, sd)] = float(np.quantile(
                    [clean[rng.integers(0, len(clean), b)].mean() for _ in range(300)], 0.95))
                for ci, c in enumerate(conds):
                    kind, idx, _ = c.split("|")
                    for s in np.unique(subj):
                        m = (df.dataset == ds) & (df.model == model) & (df.regime == regime) & (df.seed == sd) & \
                            (df.fault == kind) & (df.sev_idx == int(idx)) & (df.subject == s)
                        df.loc[m, "disagree"] = d[ci][subj == s].mean()
    return thr


def add_labels(df):
    clean = df[df.fault == "clean"].set_index(KEYS + ["subject"]).accuracy.rename("clean_acc")
    df = df.join(clean, on=KEYS + ["subject"])
    df["drop"] = df.clean_acc - df.accuracy
    df["broken"] = df["drop"] >= 0.10
    df["harmless"] = df["drop"] < 0.02
    return df


def breakdown_point(acc, clean):
    """acc: accuracies at positions 1..9; position 0 is clean. Interpolated position of a 10 point drop."""
    target = clean - 0.10
    prev_pos, prev = 0, clean
    for pos, a in enumerate(acc, start=1):
        if a <= target:
            return pos - 1 + (prev - target) / max(prev - a, 1e-9)
        prev_pos, prev = pos, a
    return np.nan


def main(results):
    out = os.path.join(results, "analysis")
    os.makedirs(out, exist_ok=True)
    df, refs = load(results)
    dis_thr = add_disagreement(df, results)
    df = add_labels(df)
    ps.use()

    # ---- breakdown points
    rows = []
    for k, g in df[df.fault != "clean"].groupby(KEYS + ["fault"]):
        curve = g.groupby("sev_idx").accuracy.mean().reindex(range(1, 10)).values
        clean = df[(df.fault == "clean") & (df.dataset == k[0]) & (df.model == k[1]) & (df.regime == k[2]) &
                   (df.seed == k[3])].accuracy.mean()
        rows.append(dict(zip(KEYS + ["fault"], k), clean_acc=clean, breakdown=breakdown_point(curve, clean)))
    bp = pd.DataFrame(rows)
    bps = bp.groupby(["dataset", "model", "regime", "fault"]).breakdown.agg(
        mean="mean", sd="std", broke_in=lambda x: x.notna().mean()).reset_index()
    bps.round(2).to_csv(os.path.join(out, "breakpoints.csv"), index=False)

    # ---- AUROC of every detector, broken versus not
    rows = []
    for k, g in df[df.fault != "clean"].groupby(["dataset", "model", "regime", "fault"]):
        for d in DETECTORS:
            gg = g.dropna(subset=[d])
            if gg.broken.nunique() == 2 and gg.broken.sum() >= 5 and (~gg.broken).sum() >= 5:
                rows.append(dict(zip(["dataset", "model", "regime", "fault"], k), detector=d,
                                 auroc=roc_auc_score(gg.broken, gg[d]), n=len(gg), broken_share=gg.broken.mean()))
    au = pd.DataFrame(rows)
    au.round(3).to_csv(os.path.join(out, "auroc.csv"), index=False)

    # ---- alarms
    def thr(row, d):
        if d == "disagree":
            return dis_thr.get((row.dataset, row.model, row.regime, row.seed), np.nan)
        return refs[(row.dataset, row.seed)][f"{row.model}__{row.regime}"]["thresholds"][d]
    tmap = {}
    for (ds, model, regime, seed), _ in df.groupby(KEYS):
        r = pd.Series(dict(dataset=ds, model=model, regime=regime, seed=seed))
        for d in DEPLOYABLE:
            tmap[(ds, model, regime, seed, d)] = thr(r, d)
    arows, lrows = [], []
    for d in DEPLOYABLE:
        df[f"alarm_{d}"] = [x > tmap[(a, b, c, e, d)] if pd.notna(x) else np.nan
                            for x, a, b, c, e in zip(df[d], df.dataset, df.model, df.regime, df.seed)]
    for (ds, model, regime), g in df.groupby(["dataset", "model", "regime"]):
        for d in DEPLOYABLE:
            a = g[f"alarm_{d}"].astype(float)
            arows.append(dict(dataset=ds, model=model, regime=regime, detector=d,
                              false_alarm_harmless=a[g.harmless].mean(), false_alarm_clean=a[g.fault == "clean"].mean(),
                              detection_broken=a[g.broken].mean()))
    for k, g in df[df.fault != "clean"].groupby(KEYS + ["fault"]):
        brk = bp[(bp.dataset == k[0]) & (bp.model == k[1]) & (bp.regime == k[2]) & (bp.seed == k[3]) &
                 (bp.fault == k[4])].breakdown.iloc[0]
        for d in DEPLOYABLE:
            if g[f"alarm_{d}"].isna().all():            # no score or threshold: not the same as a missed alarm
                continue
            share = g.groupby("sev_idx")[f"alarm_{d}"].apply(lambda s: s.astype(float).mean())
            first = share[share >= 0.5].index.min() if (share >= 0.5).any() else np.nan
            lrows.append(dict(zip(KEYS + ["fault"], k), detector=d, breakdown=brk, alarm_point=first,
                              lead=brk - first if pd.notna(brk) and pd.notna(first) else np.nan,
                              missed=bool(pd.notna(brk) and pd.isna(first))))
    al = pd.DataFrame(arows)
    lead = pd.DataFrame(lrows)
    al.round(3).to_csv(os.path.join(out, "alarms.csv"), index=False)
    lead.round(3).to_csv(os.path.join(out, "lead_times.csv"), index=False)

    # ---- real subjects at clean condition (PAMAP2 subject 108 is left handed)
    cl = df[df.fault == "clean"].groupby(["dataset", "model", "regime", "subject"])[DETECTORS[:4] + ["accuracy"]].mean()
    cl.round(4).to_csv(os.path.join(out, "clean_subjects.csv"))

    # ---- report
    print(f"batches: {len(df)}; datasets {sorted(df.dataset.unique())}; seeds {sorted(df.seed.unique())}")
    print("\nBreakdown point (position 1-9, nan = never breaks), mean over seeds:")
    print(bps.pivot_table(index=["dataset", "model", "regime"], columns="fault", values="mean").round(1).to_string())
    print("\nAUROC (broken vs not), mean over models and regimes:")
    print(au.pivot_table(index=["dataset", "detector"], columns="fault", values="auroc").round(2).to_string())
    print("\nAlarm rates: false alarms on harmless / clean batches, detection of broken batches (mean over groups):")
    print(al.groupby("detector")[["false_alarm_harmless", "false_alarm_clean", "detection_broken"]].mean().round(3).to_string())
    print("\nMedian lead (positions) and missed share, by detector and fault:")
    print(lead.groupby(["detector", "fault"]).agg(lead=("lead", "median"), missed=("missed", "mean")).round(2).unstack().to_string())

    # ---- figures
    datasets = sorted(df.dataset.unique())
    fig, axes = ps.plt.subplots(len(datasets), 4, figsize=(ps.TEXT, 1.15 * len(datasets) + 0.5), sharey=True, squeeze=False)
    colours = {("resnet", "clean"): "#0072B2", ("resnet", "aug"): "#56B4E9", ("cnn", "clean"): "#D55E00", ("cnn", "aug"): "#E69F00",
               ("inception", "clean"): "#009E73", ("inception", "aug"): "#8FD3BD",
               ("deepconvlstm", "clean"): "#7B3294", ("deepconvlstm", "aug"): "#CC79A7",
               ("rf", "clean"): "#000000", ("rf", "aug"): "#999999"}
    for i, ds in enumerate(datasets):
        for j, f in enumerate(FAULTS):
            ax = axes[i, j]
            for (m, r), col in colours.items():
                g = df[(df.dataset == ds) & (df.model == m) & (df.regime == r)]
                if g.empty:
                    continue
                curves = []
                for sd, gs in g.groupby("seed"):
                    c0 = gs[gs.fault == "clean"].accuracy.mean()
                    cur = gs[gs.fault == f].groupby("sev_idx").accuracy.mean().reindex(range(1, 10)).values
                    curves.append(np.r_[c0, cur] * 100)
                C = np.array(curves)
                ax.plot(range(10), C.mean(0), color=col, lw=1.1, label=f"{m} {r}")
                ax.fill_between(range(10), C.mean(0) - C.std(0), C.mean(0) + C.std(0), color=col, alpha=0.15, lw=0)
            if i == 0:
                ax.set_title(ps.LABEL[f])
            if j == 0:
                ax.set_ylabel(f"{ps.LABEL[ds]}\naccuracy (%)")
            ax.set_xticks([0, 3, 6, 9])
    for ax in axes[-1]:
        ax.set_xlabel("severity position")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.5, w_pad=0.5)
    ps.savefig(fig, os.path.join(out, "fig_breakdown_curves"))
    if len(au):
        piv = au.pivot_table(index="detector", columns="fault", values="auroc").reindex(DETECTORS)[FAULTS]
        fig, ax = ps.plt.subplots(figsize=(ps.COL, 2.0))
        im = ax.imshow(piv.values, vmin=0.4, vmax=1.0, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(FAULTS)), [ps.LABEL[f] for f in FAULTS], rotation=20)
        ax.set_yticks(range(len(piv)), piv.index)
        for (r, c), v in np.ndenumerate(piv.values):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v < 0.75 else "black")
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="AUROC")
        fig.tight_layout()
        ps.savefig(fig, os.path.join(out, "fig_auroc"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_breakdown")
    main(ap.parse_args().results_dir)
