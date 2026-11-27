"""Best-pipeline analysis: every criterion for every candidate, selection on validation only.

Reads best_seed*_subject.csv (test accuracy per subject, condition) and best_seed*_cost.json
(validation score, parameters, MACs, CPU latency, training time). Writes to
<results>/analysis_best/:
  criteria_table.csv    one row per candidate: clean / mean-corrupted / worst-condition / worst-subject
                        accuracy, macro-F1, parameters, MACs, CPU ms per window, training seconds,
                        validation score (the ONLY quantity used for selection)
  best_vs_nonkalman.csv paired difference (subject bootstrap) between the best Kalman-family and the
                        best non-Kalman candidate, both chosen on validation subjects
  fig_best_candidates.png
Kalman family = signal-level Kalman (sigkf), trained post-pool Kalman layer (kf_post), Kalman filter on
the logits (kalman_logit); everything else (none, ema, ma, hmm) is non-Kalman.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import plot_style as ps
from kalmanhar import config as cfg
from kalmanhar.metrics import bootstrap_ci, bootstrap_test

EQUIV_MARGIN = 1.0            # points; TOST equivalence margin for best Kalman vs best non-Kalman

KALMAN = ("sigkf", "kf_post", "kalman_logit")
CORR = ["awgn", "drift", "spikes", "dropout"]


def load(results):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(results, "best_seed*_subject.csv")))])
    df["severity"] = df["severity"].astype(str)
    level = {(k, str(s)): i + 1 for k, ss in cfg.SEVERITIES.items() for i, s in enumerate(ss)}
    df["level"] = [0 if k == "clean" else level.get((k, s), 3) for k, s in zip(df.corruption, df.severity)]
    costs = {}
    for f in sorted(glob.glob(os.path.join(results, "best_seed*_cost.json"))):
        for name, c in json.load(open(f)).items():
            costs.setdefault(name, []).append(c)
    return df, costs


def main(results):
    out = os.path.join(results, "analysis_best")
    os.makedirs(out, exist_ok=True)
    df, costs = load(results)
    per = df.groupby(["variant", "corruption", "level", "subject"])[["accuracy", "macro_f1"]].mean().reset_index()
    rows = []
    for v, g in per.groupby("variant"):
        cond = g.groupby(["corruption", "level"]).accuracy.mean()
        corr = cond[cond.index.get_level_values(0) != "clean"]
        subj = g.groupby("subject").accuracy.mean()
        stage = v.split("|")[2]
        c = costs.get(v, [{}])
        mean = lambda k: float(np.nanmean([x.get(k, np.nan) for x in c]))      # noqa: E731
        rows.append(dict(
            candidate=v, backbone=v.split("|")[0], training=v.split("|")[1], stage=stage,
            family="Kalman" if stage in KALMAN else "non-Kalman",
            clean_acc=100 * cond[("clean", 0)], clean_f1=100 * g[g.corruption == "clean"].macro_f1.mean(),
            mean_corrupted_acc=100 * corr.mean(), worst_condition_acc=100 * corr.min(),
            worst_subject_acc=100 * subj.min(),
            params=mean("params"), macs=mean("macs"), cpu_ms=mean("cpu_ms"), train_s=mean("train_s"),
            val_score=100 * mean("val_score")))
    tab = pd.DataFrame(rows).sort_values("val_score", ascending=False)
    tab["selected_by_val"] = False
    tab.loc[tab.index[0], "selected_by_val"] = True
    tab.to_csv(os.path.join(out, "criteria_table.csv"), index=False)
    show = tab[["candidate", "family", "val_score", "clean_acc", "mean_corrupted_acc", "worst_condition_acc",
                "worst_subject_acc", "params", "macs", "cpu_ms"]].round(1)
    print("Candidates ranked by VALIDATION score (selection uses validation subjects only):")
    print(show.head(15).to_string(index=False))

    best_k = tab[tab.family == "Kalman"].iloc[0]
    best_n = tab[tab.family == "non-Kalman"].iloc[0]
    print(f"\nbest Kalman-family (by val): {best_k.candidate}  val={best_k.val_score:.1f}")
    print(f"best non-Kalman    (by val): {best_n.candidate}  val={best_n.val_score:.1f}")
    pk = per[per.variant == best_k.candidate].set_index(["corruption", "level", "subject"]).accuracy
    pn = per[per.variant == best_n.candidate].set_index(["corruption", "level", "subject"]).accuracy
    d = (pk - pn).reset_index()
    cmp = []
    groups = {"clean": d[d.corruption == "clean"]}
    for c in CORR:
        groups[c] = d[d.corruption == c]
    groups["all_corrupted"] = d[d.corruption != "clean"]
    for name, g in groups.items():
        per_subject = g.groupby("subject").accuracy.mean().values * 100
        m, lo, hi = bootstrap_ci(per_subject, 7)
        t = bootstrap_test(per_subject, 7, margin=EQUIV_MARGIN)
        cmp.append(dict(kalman=best_k.candidate, non_kalman=best_n.candidate, condition=name, delta=m, lo=lo, hi=hi,
                        significant=bool(lo > 0 or hi < 0), ci_width=hi - lo, lo90=t["lo90"], hi90=t["hi90"],
                        equivalent_1pt=t["equivalent"], n_subjects=len(per_subject)))
    cmp = pd.DataFrame(cmp)
    cmp.to_csv(os.path.join(out, "best_vs_nonkalman.csv"), index=False)
    print("\nBest Kalman-family minus best non-Kalman (accuracy points, 95% CI over test subjects):")
    print(cmp.round(2).to_string(index=False))

    ps.use()
    fig, ax = plt.subplots(figsize=(ps.COL, max(2.5, 0.11 * len(tab))))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    t = tab.iloc[::-1]
    y = np.arange(len(t))
    colors = [ps.FAMILY_COLOR["Kalman"] if f == "Kalman" else ps.FAMILY_COLOR["non-Kalman"] for f in t.family]
    ax.barh(y, t.mean_corrupted_acc, color=colors, height=0.7, lw=0, label="mean over 12 corrupted conditions")
    ax.scatter(t.clean_acc, y, color="#222222", s=4, zorder=3, lw=0, label="clean")
    ax.set_yticks(y)
    ax.set_yticklabels(t.candidate, fontsize=4.5)
    ax.set_xlim(max(0, t.mean_corrupted_acc.min() - 5), 100)
    ax.set_xlabel("accuracy (%); sorted by validation score, best at top")
    from matplotlib.patches import Patch
    h = [Patch(color=ps.FAMILY_COLOR["Kalman"], label="Kalman family"),
         Patch(color=ps.FAMILY_COLOR["non-Kalman"], label="non-Kalman"),
         plt.Line2D([], [], color="#222222", marker="o", ms=2, lw=0, label="clean accuracy")]
    ax.legend(handles=h, loc="lower right", fontsize=5.5, frameon=True, framealpha=0.9, edgecolor="none")
    fig.tight_layout()
    ps.savefig(fig, os.path.join(out, "fig_best_candidates"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
