"""Held-out corruption analysis (experiments/run_heldout.py).

For each corruption type h and level, the model trained without h (aug_wo_h) is compared on h with:
  clean        clean-trained CNN            -> does augmentation transfer to an unseen corruption?
  clean_sigkf  clean CNN + adaptive Kalman  -> does it beat the best signal filter on that corruption?
  aug_all      augmentation including h     -> how much is lost by not having seen h?
Paired differences over test subjects (mean of seeds per subject), 95% bootstrap intervals.
"""
import argparse
import glob
import os

import pandas as pd

from kalmanhar import config as cfg
from kalmanhar.metrics import bootstrap_ci

KINDS = ("awgn", "drift", "spikes", "dropout")
REFS = ("clean", "clean_sigkf", "aug_all")


def load(results):
    files = sorted(glob.glob(os.path.join(results, "ho_seed*_subject.csv")))
    if not files:
        raise SystemExit(f"no ho_seed*_subject.csv in {results}")
    df = pd.concat([pd.read_csv(f) for f in files])
    df["severity"] = df["severity"].astype(str)
    level = {(k, str(s)): i + 1 for k, ss in cfg.SEVERITIES.items() for i, s in enumerate(ss)}
    df["level"] = [0 if k == "clean" else level.get((k, s), -1) for k, s in zip(df.corruption, df.severity)]
    seeds = sorted(df.seed.unique())
    return df.groupby(["variant", "corruption", "level", "subject"]).accuracy.mean().reset_index(), seeds


def main(results):
    out = os.path.join(results, "analysis_heldout")
    os.makedirs(out, exist_ok=True)
    ps, seeds = load(results)
    acc = lambda v, c, l: ps[(ps.variant == v) & (ps.corruption == c) & (ps.level == l)].set_index("subject").accuracy

    rows, table = [], []
    for h in KINDS:
        for lvl in sorted(ps[ps.corruption == h].level.unique()):
            held = acc(f"aug_wo_{h}", h, lvl)
            if held.empty:
                continue
            line = {"held_out": h, "level": lvl, "aug_wo": held.mean() * 100}
            for ref in REFS:
                r = acc(ref, h, lvl).reindex(held.index)
                m, lo, hi = bootstrap_ci((held - r).values * 100, 100 + lvl)
                rows.append(dict(held_out=h, level=lvl, ref=ref, delta=m, lo=lo, hi=hi,
                                 significant=bool(lo > 0 or hi < 0)))
                line[ref] = r.mean() * 100
            table.append(line)
        # clean-data cost of training without h
        c = acc(f"aug_wo_{h}", "clean", 0)
        if not c.empty:
            table.append({"held_out": h, "level": 0, "aug_wo": c.mean() * 100,
                          **{ref: acc(ref, "clean", 0).reindex(c.index).mean() * 100 for ref in REFS}})
    paired = pd.DataFrame(rows)
    acc_tab = pd.DataFrame(table)[["held_out", "level", "clean", "clean_sigkf", "aug_all", "aug_wo"]]
    paired.to_csv(os.path.join(out, "heldout_paired.csv"), index=False)
    acc_tab.round(2).to_csv(os.path.join(out, "heldout_accuracy.csv"), index=False)

    print(f"seeds={seeds}  accuracy (%) on the held-out corruption (level 0 = clean data)")
    print(acc_tab.round(1).to_string(index=False))
    sev = paired[paired.level == 3].copy()
    sev["cell"] = [f"{d:+.1f} [{lo:+.1f},{hi:+.1f}]{'*' if s else ''}"
                   for d, lo, hi, s in zip(sev.delta, sev.lo, sev.hi, sev.significant)]
    print("\nSevere level: aug_wo_<h> minus reference, on corruption h (points, 95% CI; * = excludes 0)")
    print(sev.pivot(index="held_out", columns="ref", values="cell")[list(REFS)].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
