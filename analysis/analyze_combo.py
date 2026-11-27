"""Augmentation + matched filter front end on a held-out corruption (experiments/run_heldout.py --combo).

Question: does a filter in front of an augmented model cover the corruption the augmentation never saw?
For each held-out type h and front end f (rts, base, both), on h:
  aug_wo_h_f  vs  aug_wo_h       (does the filter add to augmentation?)
  aug_wo_h_f  vs  clean_f        (does augmentation add to the filter?)
  aug_wo_h_f  vs  aug_all        (how close to having seen h?)
  aug_wo_h_f  vs  clean          (total gain over an undefended model)
and on clean data, aug_all_f vs aug_all (cost of the filter). Paired over test subjects (seed-averaged),
95% bootstrap intervals, Benjamini-Hochberg over all comparisons. Every model comes from the same run.

Outputs: analysis_combo/combo_accuracy.csv, combo_paired.csv.
"""
import argparse
import os

import pandas as pd

from analysis.analyze_heldout import load
from kalmanhar import config as cfg
from kalmanhar.metrics import bh_fdr, bootstrap_test

KINDS = ("awgn", "drift", "spikes", "dropout")
FRONTS = ("rts", "base", "both")


def main(results):
    out = os.path.join(results, "analysis_combo")
    os.makedirs(out, exist_ok=True)
    df = load(results, "hc_seed*_subject.csv")
    ps = df.groupby(["variant", "corruption", "level", "subject"]).accuracy.mean().reset_index()
    acc = lambda v, c, l: ps[(ps.variant == v) & (ps.corruption == c) & (ps.level == l)].set_index("subject").accuracy

    table, rows = [], []
    for h in KINDS:
        for lvl in (0, 3):
            cond = ("clean", 0) if lvl == 0 else (h, lvl)
            line = {"held_out": h, "level": lvl, "clean": acc("clean", *cond).mean() * 100,
                    "aug_without": acc(f"aug_wo_{h}", *cond).mean() * 100, "aug_with": acc("aug_all", *cond).mean() * 100}
            for f in FRONTS:
                line[f"clean_{f}"] = acc(f"clean_{f}", *cond).mean() * 100
                line[f"aug_without_{f}"] = acc(f"aug_wo_{h}_{f}", *cond).mean() * 100
                if lvl == 0:
                    continue
                a = acc(f"aug_wo_{h}_{f}", *cond)
                for ref in (f"aug_wo_{h}", f"clean_{f}", "aug_all", "clean"):
                    r = acc(ref, *cond).reindex(a.index)
                    t = bootstrap_test((a - r).values * 100, 300 + lvl)
                    rows.append(dict(held_out=h, front=f, ref=ref.replace(f"_wo_{h}", "_without"), delta=t["mean"],
                                     lo=t["lo95"], hi=t["hi95"], p_value=t["p"]))
            table.append(line)
    for f in FRONTS:                                          # clean-data cost of the front end
        a, r = acc(f"aug_all_{f}", "clean", 0), acc("aug_all", "clean", 0)
        t = bootstrap_test((a - r.reindex(a.index)).values * 100, 399)
        rows.append(dict(held_out="none (clean data)", front=f, ref="aug_all", delta=t["mean"], lo=t["lo95"],
                         hi=t["hi95"], p_value=t["p"]))
    paired = pd.DataFrame(rows)
    paired["q_value"], paired["significant_fdr"] = bh_fdr(paired.p_value.values)
    acc_tab = pd.DataFrame(table)
    paired.to_csv(os.path.join(out, "combo_paired.csv"), index=False)
    acc_tab.round(2).to_csv(os.path.join(out, "combo_accuracy.csv"), index=False)

    print(f"seeds={sorted(df.seed.unique())}. Accuracy (%) on the held-out type (level 0 = clean, 3 = severe):")
    print(acc_tab.round(1).to_string(index=False))
    paired["cell"] = [f"{d:+.1f} [{lo:+.1f},{hi:+.1f}]{'*' if s else ''}"
                      for d, lo, hi, s in zip(paired.delta, paired.lo, paired.hi, paired.significant_fdr)]
    print("\nAugmentation without h + front end, minus reference, on h at the severe level "
          "(last rows: clean-data cost; * = significant after BH-FDR)")
    print(paired.pivot_table(index=["held_out", "front"], columns="ref", values="cell", aggfunc="first").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
