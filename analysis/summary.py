"""Write results_summary.md: every key table from the analysis stages in one readable file."""
import argparse
import glob
import json
import os

import pandas as pd

from kalmanhar import config as cfg


def block(title, path, **kw):
    if not os.path.exists(path):
        return f"## {title}\n\n(not available: {os.path.basename(path)} missing)\n\n"
    df = pd.read_csv(path, **kw)
    return f"## {title}\n\n```\n{df.round(2).to_string(index=False)}\n```\n\n"


def main(results):
    a, fk = os.path.join(results, "analysis"), os.path.join(results, "analysis_feature_kalman")
    out = ["# Results summary (generated)\n"]
    env = os.path.join(results, "environment.txt")
    if os.path.exists(env):
        out.append(f"```\n{open(env).read().strip()}\n```\n")
    out.append("Accuracy numbers are subject-averaged over the held-out test subjects, mean over seeds; "
               "'*' / CIs are 95% bootstrap intervals over subjects. Corruptions are synthetic stress tests.\n")
    out.append(block("Main grid: accuracy (%) at the severe level and clean", os.path.join(a, "table_severe_accuracy.csv")))
    p = os.path.join(a, "paired_vs_none.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        d = d[d.metric == "accuracy"]
        sig = d[d.significant]
        out.append(f"## Main grid: paired change vs no preprocessing\n\n{len(sig)} of {len(d)} comparisons significant "
                   f"(helps {int((sig.mean_delta > 0).sum())}, hurts {int((sig.mean_delta < 0).sum())}).\n\n"
                   f"Mean change (accuracy points) by preprocessing and corruption, averaged over models and severities:\n\n```\n"
                   f"{(d[d.corruption != 'clean'].groupby(['prep', 'corruption']).mean_delta.mean().unstack() * 100).round(1).to_string()}\n```\n\n"
                   f"Clean-data effect (points):\n\n```\n{(d[d.corruption == 'clean'].assign(delta=lambda x: x.mean_delta * 100)[['model', 'prep', 'delta', 'significant']]).round(2).to_string(index=False)}\n```\n\n")
    out.append(block("Feature-space Kalman: change vs the plain CNN (severe level, points)", os.path.join(fk, "table_delta_severe.csv")))
    out.append(block("Feature-space Kalman: change after subtracting each variant's clean-data change", os.path.join(fk, "table_context_controlled_severe.csv")))
    out.append(block("Training-free smoothing controls: change vs their own baseline", os.path.join(fk, "control_delta_vs_own_baseline.csv")))
    out.append(block("Post-pool Kalman minus training-free controls", os.path.join(fk, "control_head_to_head.csv")))
    out.append(block("Noise-aware training: absolute accuracy (%)", os.path.join(fk, "noiseaware_accuracy.csv")))
    ab = os.path.join(results, "analysis_best")
    out.append(block("Best-pipeline search: candidates ranked by validation score", os.path.join(ab, "criteria_table.csv")))
    out.append(block("Best Kalman-family minus best non-Kalman candidate (validation-selected)", os.path.join(ab, "best_vs_nonkalman.csv")))
    out.append(block("Literature comparison", os.path.join(a, "table_literature.csv")))
    tp = os.path.join(results, "tuned_params.json")
    if os.path.exists(tp):
        out.append(f"## Tuned preprocessing parameters (validation subjects only)\n\n```\n{json.dumps(json.load(open(tp))['best'], indent=1)}\n```\n")
    open(os.path.join(results, "results_summary.md"), "w").write("\n".join(out))
    print(f"wrote {os.path.join(results, 'results_summary.md')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
