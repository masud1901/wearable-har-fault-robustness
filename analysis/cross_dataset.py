"""Cross-dataset summary: all criteria on all datasets, verdicts for the four hypotheses.

Reads the per-dataset analysis outputs under <results-root>/<dataset>/ and writes to
<results-root>/cross_dataset/:
  table_models_by_prep.csv   clean and mean-corrupted accuracy per dataset x model x preprocessing step
  hypotheses.csv / .md       H1-H4 evidence per dataset (see README section Hypotheses (H1-H4))
  best_pipeline.csv          per dataset: validation-selected pipeline, best Kalman vs best non-Kalman
  best_rank.csv              average rank of each candidate across datasets
  published_reference.csv    published macro-F1 on the same datasets (settings differ; see notes column)
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATASETS = ["uci_har", "motionsense", "wisdm", "pamap2"]

# Published macro-F1 (%), mu-Bi-ConvLSTM paper (arXiv:2602.06523) Table III, which re-runs DeepConvLSTM,
# TinyHAR and TinierHAR on the same eight benchmarks. Their splits/windowing are their own, so these
# numbers are context, not a like-for-like comparison with ours.
PUBLISHED = [
    ("DeepConvLSTM", "uci_har", 93.61), ("TinyHAR", "uci_har", 96.53), ("TinierHAR", "uci_har", 96.37),
    ("DeepConvLSTM", "motionsense", 91.64), ("TinyHAR", "motionsense", 92.67), ("TinierHAR", "motionsense", 91.99),
    ("DeepConvLSTM", "wisdm", 81.25), ("TinyHAR", "wisdm", 77.09), ("TinierHAR", "wisdm", 83.06),
    ("DeepConvLSTM", "pamap2", 66.20), ("TinyHAR", "pamap2", 73.22), ("TinierHAR", "pamap2", 74.07),
]


def read(path, **kw):
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


def main(root):
    out = os.path.join(root, "cross_dataset")
    os.makedirs(out, exist_ok=True)
    present = [d for d in DATASETS if os.path.isdir(os.path.join(root, d))]
    if not present:
        print(f"no dataset directories under {root}; nothing to summarise")
        return
    tab, hyp, best_rows, ranks = [], [], [], []
    for d in present:
        base = os.path.join(root, d)
        agg = read(os.path.join(base, "analysis", "aggregate.csv"))
        if agg is not None:
            agg["acc"] = agg.accuracy * 100
            for (m, p), g in agg.groupby(["model", "prep"]):
                clean = g[g.corruption == "clean"].acc.mean()
                corr = g[g.corruption != "clean"].acc.mean()
                worst = g[g.corruption != "clean"].groupby(["corruption", "level"]).acc.mean().min()
                tab.append(dict(dataset=d, model=m, prep=p, clean=clean, mean_corrupted=corr, worst_condition=worst))
        # ---- H2: effect depends on corruption / severity / model
        pn = read(os.path.join(base, "analysis", "paired_vs_none.csv"))
        h = dict(dataset=d)
        if pn is not None:
            pn = pn[pn.metric == "accuracy"]
            sig = pn[pn.significant]
            h.update(H2_n_comparisons=len(pn), H2_n_significant=len(sig), H2_helps=int((sig.mean_delta > 0).sum()),
                     H2_hurts=int((sig.mean_delta < 0).sum()))
            flips = 0
            for (m, p), g in pn[pn.corruption != "clean"].groupby(["model", "prep"]):
                s = g[g.significant]
                flips += int((s.mean_delta > 0).any() and (s.mean_delta < 0).any())
            h["H2_pairs_with_sign_flip"] = flips
        # ---- H3: SNR vs accuracy
        if agg is not None:
            b = agg[agg.corruption != "clean"]
            same, loss, sp, n = 0, [], [], 0
            for _, g in b.groupby(["model", "corruption", "level"]):
                if len(g) < 3:
                    continue
                n += 1
                same += g.loc[g.signal_snr_db.idxmax()].prep == g.loc[g.acc.idxmax()].prep
                loss.append(g.acc.max() - g.loc[g.signal_snr_db.idxmax()].acc)
                sp.append(spearmanr(g.signal_snr_db, g.acc)[0])
            h.update(H3_conditions=n, H3_best_snr_is_best_acc=int(same), H3_median_spearman=float(np.nanmedian(sp)),
                     H3_mean_loss_pts=float(np.mean(loss)))
            # ---- H4: adaptive vs fixed Kalman
            w = b[b.prep.isin(["kalman_fixed", "kalman_adaptive"])].pivot_table(
                index=["model", "corruption", "level"], columns="prep", values="acc")
            diff = (w.kalman_adaptive - w.kalman_fixed).groupby("corruption").mean()
            for c, v in diff.items():
                h[f"H4_adaptive_minus_fixed_{c}"] = float(v)
        # ---- H1: pre-pool vs post-pool (feature-space Kalman)
        pv = read(os.path.join(base, "analysis_feature_kalman", "paired_vs_v0.csv"))
        if pv is not None:
            c = pv[pv.corruption != "clean"].copy()
            c["delta"] *= 100
            for v in ("v2_pre_fixed_e2e", "v2_pre_adaptive_e2e", "v3_post_fixed_e2e", "v3_post_adaptive_e2e",
                      "v2_pre_fixed_plugin", "v2_pre_adaptive_plugin", "v3_post_fixed_plugin", "v3_post_adaptive_plugin"):
                h[f"H1_{v}"] = float(c[c.variant == v].delta.mean())
            pre = np.mean([h["H1_v2_pre_fixed_e2e"], h["H1_v2_pre_adaptive_e2e"]])
            post = np.mean([h["H1_v3_post_fixed_e2e"], h["H1_v3_post_adaptive_e2e"]])
            h["H1_pre_minus_post_trained"] = float(pre - post)
        hyp.append(h)
        # ---- best pipeline
        ct = read(os.path.join(base, "analysis_best", "criteria_table.csv"))
        if ct is not None:
            sel = ct[ct.selected_by_val].iloc[0]
            bk, bn = ct[ct.family == "Kalman"].iloc[0], ct[ct.family == "non-Kalman"].iloc[0]
            cmp = read(os.path.join(base, "analysis_best", "best_vs_nonkalman.csv"))
            allc = cmp[cmp.condition == "all_corrupted"].iloc[0] if cmp is not None else None
            best_rows.append(dict(dataset=d, selected=sel.candidate, selected_family=sel.family,
                                  best_kalman=bk.candidate, best_nonkalman=bn.candidate,
                                  kalman_minus_nonkalman_all_corrupted=None if allc is None else allc.delta,
                                  lo=None if allc is None else allc.lo, hi=None if allc is None else allc.hi,
                                  params_selected=sel.params, macs_selected=sel.macs, cpu_ms_selected=sel.cpu_ms))
            ct = ct.assign(dataset=d)
            for col in ("clean_acc", "mean_corrupted_acc", "worst_condition_acc", "val_score"):
                ct[f"rank_{col}"] = ct[col].rank(ascending=False)
            ranks.append(ct[["candidate", "family", "dataset", "clean_acc", "mean_corrupted_acc", "worst_condition_acc",
                             "worst_subject_acc", "val_score", "params", "macs", "cpu_ms",
                             "rank_clean_acc", "rank_mean_corrupted_acc", "rank_worst_condition_acc", "rank_val_score"]])
    pd.DataFrame(tab).round(2).to_csv(os.path.join(out, "table_models_by_prep.csv"), index=False)
    H = pd.DataFrame(hyp)
    H.round(3).to_csv(os.path.join(out, "hypotheses.csv"), index=False)
    pd.DataFrame(best_rows).round(3).to_csv(os.path.join(out, "best_pipeline.csv"), index=False)
    if ranks:
        R = pd.concat(ranks)
        avg = R.groupby(["candidate", "family"]).agg(
            datasets=("dataset", "nunique"), clean=("clean_acc", "mean"), mean_corrupted=("mean_corrupted_acc", "mean"),
            worst_condition=("worst_condition_acc", "mean"), params=("params", "mean"), cpu_ms=("cpu_ms", "mean"),
            avg_rank_clean=("rank_clean_acc", "mean"), avg_rank_corrupted=("rank_mean_corrupted_acc", "mean"),
            avg_rank_worst=("rank_worst_condition_acc", "mean"), avg_rank_val=("rank_val_score", "mean")).reset_index()
        avg.sort_values("avg_rank_val").round(2).to_csv(os.path.join(out, "best_rank.csv"), index=False)
        print("Average rank across datasets (rank by validation score; lower = better):")
        print(avg.sort_values("avg_rank_val").head(12).round(2).to_string(index=False))
    pd.DataFrame(PUBLISHED, columns=["method", "dataset", "published_macro_f1"]).assign(
        source="arXiv:2602.06523 Table III (their splits and windowing)").to_csv(
        os.path.join(out, "published_reference.csv"), index=False)
    with open(os.path.join(out, "hypotheses.md"), "w") as f:
        f.write("# Hypotheses per dataset (accuracy points; severe+mild+moderate conditions pooled)\n\n")
        try:
            f.write(H.round(2).T.to_markdown())
        except ImportError:                                    # tabulate not installed
            f.write(H.round(2).T.to_string())
        f.write("\n")
    print("\nHypothesis evidence per dataset:")
    print(H.round(2).T.to_string())
    if best_rows:
        print("\nBest pipeline per dataset:")
        print(pd.DataFrame(best_rows).round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results")
    main(ap.parse_args().results_root)
