"""Held-out corruption analysis (experiments/run_heldout.py).

1. Transfer. For each corruption type h, every learned remedy trained WITHOUT h (augmentation, augmentation on
   the DSP chain, learned denoiser) is compared on h with the clean CNN, the clean CNN on filtered input
   (adaptive Kalman, DSP chain) and the same remedy trained WITH h. Paired differences over test subjects
   (seed-averaged per subject), 95% bootstrap intervals, Benjamini-Hochberg over all comparisons.
2. Mechanism. Embedding invariance (cosine similarity between a window's clean and corrupted embedding) is
   related to accuracy across models and conditions (Spearman), within each corruption type.

Outputs: analysis_heldout/heldout_accuracy.csv, heldout_paired.csv, invariance.csv, invariance_vs_accuracy.csv.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from kalmanhar import config as cfg
from kalmanhar.metrics import bh_fdr, bootstrap_test

KINDS = ("awgn", "drift", "spikes", "dropout")
REFS = ("clean", "clean_sigkf", "clean_chain")


def _level(df):
    df["severity"] = df["severity"].astype(str)
    level = {(k, str(s)): i + 1 for k, ss in cfg.SEVERITIES.items() for i, s in enumerate(ss)}
    df["level"] = [0 if k == "clean" else level.get((k, s), -1) for k, s in zip(df.corruption, df.severity)]
    return df


def load(results, pattern):
    files = sorted(glob.glob(os.path.join(results, pattern)))
    if not files:
        raise SystemExit(f"no {pattern} in {results}")
    return _level(pd.concat([pd.read_csv(f) for f in files]))


def families(h):
    """(name, model trained without h, same model trained with h) for each learned remedy."""
    return [("aug", f"aug_wo_{h}", "aug_all"),
            ("aug_chain", f"aug_wo_{h}_chain", "aug_all_chain"),
            ("dae", f"dae_wo_{h}", "dae_all")]


def main(results):
    out = os.path.join(results, "analysis_heldout")
    os.makedirs(out, exist_ok=True)
    df = load(results, "ho_seed*_subject.csv")
    seeds = sorted(df.seed.unique())
    ps = df.groupby(["variant", "corruption", "level", "subject"]).accuracy.mean().reset_index()
    acc = lambda v, c, l: ps[(ps.variant == v) & (ps.corruption == c) & (ps.level == l)].set_index("subject").accuracy

    rows, table = [], []
    for h in KINDS:
        for lvl in (0, 1, 2, 3):
            cond = ("clean", 0) if lvl == 0 else (h, lvl)
            line = {"held_out": h, "level": lvl}
            for v in REFS:
                line[v] = acc(v, *cond).mean() * 100
            for fam, wo, w in families(h):
                a_wo = acc(wo, *cond)
                if a_wo.empty:
                    continue
                line[f"{fam}_without"], line[f"{fam}_with"] = a_wo.mean() * 100, acc(w, *cond).mean() * 100
                if lvl == 0:
                    continue
                for ref in REFS + (w,):
                    r = acc(ref, *cond).reindex(a_wo.index)
                    t = bootstrap_test((a_wo - r).values * 100, 100 + lvl)
                    rows.append(dict(held_out=h, level=lvl, family=fam, model=wo, ref=ref, delta=t["mean"],
                                     lo=t["lo95"], hi=t["hi95"], p_value=t["p"]))
            table.append(line)
    paired = pd.DataFrame(rows)
    paired["q_value"], paired["significant_fdr"] = bh_fdr(paired.p_value.values)
    paired["significant"] = (paired.lo > 0) | (paired.hi < 0)
    acc_tab = pd.DataFrame(table)
    paired.to_csv(os.path.join(out, "heldout_paired.csv"), index=False)
    acc_tab.round(2).to_csv(os.path.join(out, "heldout_accuracy.csv"), index=False)

    print(f"seeds={seeds}. Accuracy (%) on the held-out corruption type (level 0 = clean data):")
    print(acc_tab.round(1).to_string(index=False))
    sev = paired[paired.level == 3].copy()
    sev["cell"] = [f"{d:+.1f} [{lo:+.1f},{hi:+.1f}]{'*' if s else ''}"
                   for d, lo, hi, s in zip(sev.delta, sev.lo, sev.hi, sev.significant_fdr)]
    sev["ref"] = [r if r in REFS else "same, trained with h" for r in sev.ref]
    print("\nSevere level, on the held-out type h: model trained without h minus reference "
          "(points, 95% CI; * = significant after BH-FDR)")
    print(sev.pivot_table(index=["held_out", "family"], columns="ref", values="cell", aggfunc="first").to_string())

    # ---- mechanism: invariance vs accuracy
    inv = load(results, "ho_seed*_inv.csv")
    inv = inv.groupby(["variant", "corruption", "level"])[["cos_sim", "rel_dist"]].mean().reset_index()
    accm = df.groupby(["variant", "corruption", "level"]).accuracy.mean().reset_index()
    both = inv.merge(accm, on=["variant", "corruption", "level"])
    both.to_csv(os.path.join(out, "invariance.csv"), index=False)
    corr = []
    for kind, g in both[both.corruption != "clean"].groupby("corruption"):
        rho, p = spearmanr(g.cos_sim, g.accuracy)
        corr.append({"corruption": kind, "n": len(g), "spearman_rho": rho, "p_value": p})
    g = both[both.corruption != "clean"]
    rho, p = spearmanr(g.cos_sim, g.accuracy)
    corr.append({"corruption": "all", "n": len(g), "spearman_rho": rho, "p_value": p})
    corr = pd.DataFrame(corr)
    corr.to_csv(os.path.join(out, "invariance_vs_accuracy.csv"), index=False)
    print("\nEmbedding invariance (clean vs corrupted cosine similarity) vs accuracy, across models and levels:")
    print(corr.round(3).to_string(index=False))
    sev_inv = both[both.level == 3].pivot(index="variant", columns="corruption", values="cos_sim")
    print("\nCosine similarity at the severe level:")
    print(sev_inv.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
