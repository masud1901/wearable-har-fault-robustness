"""Head-to-head: post-pool Kalman (V3) vs training-free temporal-smoothing controls.

The controls smooth a clean-trained CNN's outputs/features across consecutive windows with a
causal EMA / moving average (no Kalman, no training). If they match the post-pool Kalman
variants, the gain is generic temporal smoothing rather than Kalman filtering.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from kalmanhar import config as cfg
from kalmanhar.metrics import bootstrap_ci

CTRL = ["ctrl_prob_ema", "ctrl_prob_ma", "ctrl_feat_ema"]
KAL = ["v3_post_fixed_plugin", "v3_post_adaptive_plugin", "v3_post_fixed_e2e", "v3_post_adaptive_e2e",
       "v1_signal_kalman_fixed", "v1_signal_kalman_adaptive"]
CORR = ["awgn", "drift", "spikes", "dropout"]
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
    allp = pd.concat([load(results, "ctrl_seed*_subject.csv"), load(results, "fk_seed*_subject.csv")])
    acc = lambda v, c, l: allp[(allp.variant == v) & (allp.corruption == c) & (allp.level == l)].set_index("subject").accuracy
    conds = [("clean", 0)] + [(c, 3) for c in CORR]
    rows = []
    for v in CTRL + KAL:
        base = "ctrl_v0" if v in CTRL else "v0_cnn"
        for c, l in conds:
            d = (acc(v, c, l) - acc(base, c, l)).dropna().values
            m, lo, hi = bootstrap_ci(d, 21)
            rows.append(dict(variant=v, corruption=c, level=l, delta=m * 100, lo=lo * 100, hi=hi * 100,
                             sig=bool(lo > 0 or hi < 0)))
    own = pd.DataFrame(rows)
    own.to_csv(os.path.join(out, "control_delta_vs_own_baseline.csv"), index=False)
    cell = lambda d: d.assign(cell=d.delta.round(1).astype(str) + np.where(d.sig, "*", ""))
    print("Delta vs own no-smoothing baseline (accuracy points; severe level; * = 95% CI excludes 0)")
    print(cell(own).pivot(index="variant", columns="corruption", values="cell").reindex(CTRL + KAL)[COLS].to_string())
    rows = []
    for v in ("v3_post_fixed_e2e", "v3_post_adaptive_e2e", "v3_post_adaptive_plugin"):
        for k in CTRL:
            for c, l in conds:
                d = (acc(v, c, l) - acc(k, c, l)).dropna().values
                m, lo, hi = bootstrap_ci(d, 22)
                rows.append(dict(kalman=v, control=k, corruption=c, delta=m * 100, lo=lo * 100, hi=hi * 100,
                                 sig=bool(lo > 0 or hi < 0)))
    hh = pd.DataFrame(rows)
    hh.to_csv(os.path.join(out, "control_head_to_head.csv"), index=False)
    for v in ("v3_post_fixed_e2e", "v3_post_adaptive_e2e", "v3_post_adaptive_plugin"):
        g = cell(hh[hh.kalman == v]).pivot(index="control", columns="corruption", values="cell")[COLS]
        print(f"\n{v} minus control (absolute accuracy points):")
        print(g.to_string())
    ab = allp[allp.variant.isin(CTRL + ["ctrl_v0"]) & allp.level.isin([0, 3])].groupby(
        ["variant", "corruption"]).accuracy.mean().mul(100).round(1).unstack("corruption")
    print("\nControl absolute accuracy (%), clean and severe level:")
    print(ab[COLS].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
