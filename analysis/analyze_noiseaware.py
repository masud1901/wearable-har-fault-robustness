"""Noise-aware training results: paired deltas vs the corruption-trained CNN baseline, and
comparison with the clean-trained variants."""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from kalmanhar import config as cfg
from kalmanhar.metrics import bootstrap_ci

COLS = ["clean", "awgn", "drift", "spikes", "dropout"]


def load(results, pattern):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(results, pattern)))])
    df["severity"] = df["severity"].astype(str)
    level = {(k, str(s)): i + 1 for k, ss in cfg.SEVERITIES.items() for i, s in enumerate(ss)}
    df["level"] = [0 if k == "clean" else level[(k, s)] for k, s in zip(df.corruption, df.severity)]
    return df.groupby(["variant", "corruption", "level", "subject"]).accuracy.mean().reset_index()


def main(results):
    out = os.path.join(results, "analysis_feature_kalman")
    os.makedirs(out, exist_ok=True)
    na, fk = load(results, "na_seed*_subject.csv"), load(results, "fk_seed*_subject.csv")
    allp = pd.concat([na, fk])
    acc = lambda v, c, l: allp[(allp.variant == v) & (allp.corruption == c) & (allp.level == l)].set_index("subject").accuracy
    conds = [("clean", 0)] + [(c, 3) for c in ("awgn", "drift", "spikes", "dropout")]
    variants = sorted(na.variant.unique())
    rows = []
    for v in variants:                          # delta vs the corruption-trained CNN (aug_v0_cnn)
        for c, l in conds:
            d = (acc(v, c, l) - acc("aug_v0_cnn", c, l)).dropna().values
            m, lo, hi = bootstrap_ci(d, 31)
            rows.append(dict(variant=v, ref="aug_v0_cnn", corruption=c, level=l, delta=m * 100, lo=lo * 100, hi=hi * 100,
                             sig=bool(lo > 0 or hi < 0)))
    for v in ("aug_v0_cnn",):                   # corruption-trained CNN vs clean-trained CNN
        for c, l in conds:
            d = (acc(v, c, l) - acc("v0_cnn", c, l)).dropna().values
            m, lo, hi = bootstrap_ci(d, 32)
            rows.append(dict(variant=v, ref="v0_cnn", corruption=c, level=l, delta=m * 100, lo=lo * 100, hi=hi * 100,
                             sig=bool(lo > 0 or hi < 0)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "noiseaware_paired.csv"), index=False)
    cell = res.assign(cell=res.delta.round(1).astype(str) + np.where(res.sig, "*", ""))
    print("Corruption-trained models: accuracy change vs the corruption-trained CNN (severe level; * = CI excludes 0)")
    print(cell[cell.ref == "aug_v0_cnn"].pivot(index="variant", columns="corruption", values="cell")[COLS].to_string())
    print("\nCorruption-trained CNN vs clean-trained CNN:")
    print(cell[cell.ref == "v0_cnn"].pivot(index="variant", columns="corruption", values="cell")[COLS].to_string())
    ab = allp[allp.variant.isin(variants + ["v0_cnn"]) & allp.level.isin([0, 3])].groupby(
        ["variant", "corruption"]).accuracy.mean().mul(100).round(1).unstack("corruption")[COLS]
    print("\nAbsolute accuracy (%), clean and severe level:")
    print(ab.to_string())
    ab.to_csv(os.path.join(out, "noiseaware_accuracy.csv"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
