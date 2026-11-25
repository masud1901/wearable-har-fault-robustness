"""Literature comparison table: published UCI-HAR results vs our final-fit models.

Published numbers were read from the papers (abstract / results sections) and their
settings recorded; they are NOT directly comparable in every respect (see `note`).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from kalmanhar import config as cfg

PUBLISHED = [
    dict(method="Multiclass SVM, Gaussian kernel (Anguita et al., 2013)", accuracy=96.0, input="561 hand-crafted features",
         split="official 21/9 subjects, 2,947 test windows",
         note="features computed from median + 3rd-order Butterworth (20 Hz) filtered signals"),
    dict(method="1D convnet (Ronao & Cho, 2016)", accuracy=94.79, input="raw inertial signals",
         split="benchmark test set; split details not stated in the abstract", note="95.75% with added temporal FFT information"),
    dict(method="LSTM-CNN (Xia et al., 2020)", accuracy=95.78, input="raw inertial signals, 128-sample windows, 50% overlap",
         split="22 training subjects, remaining subjects test (not the official 21/9)",
         note="95.80% in their results section; two-layer LSTM then convolutions"),
]
NAMES = {"rf": "Random Forest (ours, ~156 features)", "cnn": "1D-CNN (ours)", "cnn_lstm": "CNN-LSTM (ours)"}


def main(results):
    out = os.path.join(results, "analysis")
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(results, "lit_seed*_models.csv")))
    rows = [dict(method=p["method"], pooled_accuracy=p["accuracy"], subject_accuracy=np.nan, sd=np.nan,
                 input=p["input"], split=p["split"], note=p["note"], source="published") for p in PUBLISHED]
    if files:
        df = pd.concat([pd.read_csv(f) for f in files])
        for m, g in df.groupby("model"):
            rows.append(dict(method=NAMES[m], pooled_accuracy=g.pooled_accuracy.mean() * 100,
                             subject_accuracy=g.subject_accuracy.mean() * 100, sd=g.pooled_accuracy.std() * 100,
                             input="raw 9-channel windows" if m != "rf" else "hand-crafted from raw windows",
                             split="official 21/9 subjects; final fit on all 21 training subjects",
                             note=f"mean over {g.seed.nunique()} seeds; pooled = published metric",
                             source="this work"))
    svm = os.path.join(results, "lit_svm561.json")
    if os.path.exists(svm):
        r = json.load(open(svm))
        rows.append(dict(method="RBF one-vs-rest SVM on 561 official features (ours)", pooled_accuracy=r["pooled_accuracy"] * 100,
                         subject_accuracy=r["subject_accuracy"] * 100, sd=np.nan, input="561 official UCI features",
                         split="official 21/9 subjects", note=f"params {r['params']}; pipeline benchmark", source="this work"))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "table_literature.csv"), index=False)
    with open(os.path.join(out, "table_literature.tex"), "w") as f:
        f.write("\\begin{tabular}{lrr}\n\\toprule\nMethod & Pooled acc. (\\%) & Subject-avg acc. (\\%) \\\\\n\\midrule\n")
        for _, r in t.iterrows():
            sa = "--" if np.isnan(r.subject_accuracy) else f"{r.subject_accuracy:.1f}"
            sd = "" if np.isnan(r.sd) else f" $\\pm$ {r.sd:.1f}"
            f.write(f"{r.method} & {r.pooled_accuracy:.1f}{sd} & {sa} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(t[["method", "pooled_accuracy", "subject_accuracy", "sd", "source"]].round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
