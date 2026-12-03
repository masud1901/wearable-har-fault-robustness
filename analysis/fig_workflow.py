"""Figure of the stress-test paper: the study followed through one real example (WISDM walking, added noise).

Panels: a test recording; the same with the fault; the models; accuracy against severity with the collapse point
(ResNet, clean training); the predicted classes at the strongest level (mean of the four models). Signals come from the
data, curves and shares from the result files. Needs the WISDM data and analysis/stress_summary.py run first.

    KALMANHAR_DATA_DIR=<data> python3 -m analysis.fig_workflow
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch, FancyBboxPatch

from analysis import plot_style as ps
from analysis.fig_signals import pick_run
from analysis.stress_summary import MODELS, NAME
from experiments.run_breakdown import GRIDS
from kalmanhar import config as cfg, data as D, datasets as DS, stream as S

FS, SECONDS, CHANNEL = 20, 6, 1                    # WISDM: 20 Hz, y axis
SHOWN_SNR = 5.0                                    # level 5
GREY, BLUE, ORANGE = "#8C8C8C", "#0072B2", "#D55E00"


def signals():
    cfg.DATASET = "wisdm"
    data, _, _ = D.load(0)
    X, y, subj = data["test"]
    idx = pick_run(X, y, subj)
    W, one_run = X[idx], np.zeros(len(idx), int)
    bad = S.corrupt_stream(W, one_run, "awgn", SHOWN_SNR, np.random.default_rng(0))
    n = SECONDS * FS
    clean = S._stream(W, np.arange(len(W)))[:n, CHANNEL]
    return np.arange(n) / FS, clean, S._stream(bad, np.arange(len(bad)))[:n, CHANNEL]


def curve(results):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(results, "wisdm", "bd_seed*_resnet.csv"))])
    d = d[(d.regime == "clean") & d.fault.isin(["clean", "awgn"])]
    return 100 * d.groupby("sev_idx").accuracy.mean().reindex(range(10)).values


def main(results, tables, out):
    t, clean, bad = signals()
    acc = curve(results)
    col = pd.read_csv(os.path.join(tables, "collapse.csv"))
    pos = col[(col.dataset == "wisdm") & (col.model == "resnet") & (col.regime == "clean") & (col.fault == "awgn")].pos.iloc[0]
    shares = pd.read_csv(os.path.join(tables, "class_shares_level9.csv"))
    shares = shares[(shares.dataset == "wisdm") & (shares.regime == "clean")].set_index(["fault", "cls"]).share

    ps.use()
    fig = ps.plt.figure(figsize=(ps.TEXT, 2.35))
    y0, h = 0.25, 0.52
    lefts = {"clean": (0.035, 0.145), "fault": (0.225, 0.145), "models": (0.415, 0.135),
             "curve": (0.625, 0.145), "classes": (0.865, 0.125)}
    ax = {k: fig.add_axes([x, y0, w, h]) for k, (x, w) in lefts.items()}
    titles = {"clean": "1. A test recording", "fault": "2. Add one fault", "models": "3. Run the models",
              "curve": "4. Find the collapse", "classes": "5. See what it says"}
    for k, (x, w) in lefts.items():
        fig.text(x + w / 2, 0.88, titles[k], ha="center", fontsize=8, fontweight="bold")

    lim = 1.1 * np.abs(bad).max()
    for k, sig, colour in (("clean", clean, GREY), ("fault", bad, BLUE)):
        ax[k].plot(t, sig, color=colour, lw=0.7)
        ax[k].set_ylim(-lim, lim)
        ax[k].set_xticks([0, SECONDS], ["0 s", f"{SECONDS} s"])
        ax[k].set_yticks([])
        ax[k].grid(False)
        ax[k].spines["left"].set_visible(False)

    m = ax["models"]
    m.set_xlim(0, 1)
    m.set_ylim(0, 1)
    m.axis("off")
    for i, name in enumerate(MODELS):
        y = 0.78 - i * 0.25
        m.add_patch(FancyBboxPatch((0.03, y), 0.94, 0.2, boxstyle="round,pad=0,rounding_size=0.05",
                                   fc="#F4F4F4", ec=GREY, lw=0.8))
        m.text(0.5, y + 0.1, NAME[name], ha="center", va="center", fontsize=7)

    c = ax["curve"]
    c.plot(range(10), acc, color=BLUE, marker="o", ms=2.5)
    at = float(np.interp(pos, range(10), acc))
    c.plot(pos, at, marker="o", ms=7, mfc="none", mec=ORANGE, mew=1.4)
    c.annotate("collapse\n(10 points lost)", (pos, at), xytext=(0.4, 30), fontsize=6.5, color="#333333",
               arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8, shrinkA=1, shrinkB=4))
    c.set_ylim(0, 100)
    c.set_xticks([0, 9], ["clean", "strongest"])
    c.set_yticks([0, 50, 100], ["0", "50", "100%"])

    classes = list(DS.WISDM_CLASSES)
    b = ax["classes"]
    rows = np.arange(len(classes))
    b.barh(rows - 0.2, [100 * shares[("clean", k)] for k in classes], height=0.38, color="#BBBBBB", label="clean")
    b.barh(rows + 0.2, [100 * shares[("awgn", k)] for k in classes], height=0.38, color=ORANGE, label="fault")
    b.set_yticks(rows, classes, fontsize=6)
    b.invert_yaxis()
    b.set_xlim(0, 100)
    b.set_xticks([0, 100], ["0", "100%"])
    b.grid(False)
    b.tick_params(axis="y", length=0)
    b.legend(loc="lower right", fontsize=6, handlelength=1)

    for left, right in (("clean", "fault"), ("fault", "models"), ("models", "curve"), ("curve", "classes")):
        x0 = sum(lefts[left]) + 0.006
        x1 = lefts[right][0] - {"curve": 0.038, "classes": 0.065}.get(right, 0.006)
        fig.add_artist(ConnectionPatch((x0, y0 + h / 2), (x1, y0 + h / 2), "figure fraction", "figure fraction",
                                       arrowstyle="-|>", color="#444444", lw=0.9, mutation_scale=9))

    notes = {"clean": "walking, from a person\nnot used in training",
             "fault": f"noise shown ({SHOWN_SNR:g} dB); also drift,\nspikes, missing. 9 levels each",
             "models": "trained on other people,\nclean or with faults",
             "curve": "accuracy as the noise\ngets stronger (ResNet)",
             "classes": "predictions at the\nstrongest level"}
    for k, (x, w) in lefts.items():
        fig.text(x + w / 2, 0.02, notes[k], ha="center", va="bottom", fontsize=6.5, color="#333333")

    assert len(GRIDS["awgn"]) == 9 and SHOWN_SNR in GRIDS["awgn"]
    print(f"collapse position {pos:.2f}, clean {acc[0]:.1f}%, level 9 {acc[9]:.1f}%")
    ps.savefig(fig, os.path.join(out, "fig_workflow"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_kaggle/chain/stress/results_stress")
    ap.add_argument("--tables", default="results_kaggle/chain/stress/summary")
    ap.add_argument("--out", default="report/paper_stress/figures")
    a = ap.parse_args()
    main(a.results_dir, a.tables, a.out)
