"""Illustrative figure of the four stress faults on one UCI-HAR walking signal.

The mild, moderate and severe examples are all included in the nine tested levels.
The UCI-HAR dataset is required (set KALMANHAR_DATA to its extracted directory).

    python3 -m analysis.fig_stress_signals
"""
import argparse
import os

import numpy as np

from analysis import plot_style as ps
from experiments.run_breakdown import GRIDS
from kalmanhar import config as cfg, data as D, stream as S

CHANNEL, SECONDS, SEED = 6, 6, 0                  # total acceleration, x axis
FAULTS = ["awgn", "drift", "spikes", "dropout"]
COLOR = {"awgn": "#0072B2", "drift": "#D55E00", "spikes": "#009E73", "dropout": "#CC79A7"}
LEVELS = ["Mild", "Moderate", "Severe"]
DISPLAY_LEVELS = {"awgn": (2, 4, 6), "drift": (1, 3, 5), "spikes": (1, 3, 5), "dropout": (1, 3, 5)}


def pick_run(X, y, subject, activity=0):
    """Return indices for the longest test run of one activity (walking by default)."""
    run = S.find_runs(X, subject)
    return max(
        (np.flatnonzero(run == run_id) for run_id in np.unique(run)),
        key=lambda indices: len(indices) if (y[indices] == activity).all() else -1,
    )


def main(out):
    cfg.DATASET = "uci_har"
    data, _, _ = D.load(SEED)
    X, y, subj = data["test"]
    idx = pick_run(X, y, subj)
    W, one_run = X[idx], np.zeros(len(idx), int)
    clean = S._stream(W, np.arange(len(W)))[:, CHANNEL]
    n = int(SECONDS * cfg.FS)
    start = int(np.clip(len(clean) // 2 - n // 2, 0, len(clean) - n))
    seg, t = slice(start, start + n), np.arange(n) / cfg.FS

    ps.use()
    fig, axes = ps.plt.subplots(3, 4, figsize=(ps.TEXT, 3.3), sharex=True, sharey="col")
    for j, fault in enumerate(FAULTS):
        for i, grid_index in enumerate(DISPLAY_LEVELS[fault]):
            sev_grid = GRIDS[fault][grid_index]
            sev = tuple(sev_grid) if fault == "spikes" else sev_grid
            bad = S.corrupt_stream(W, one_run, fault, sev, np.random.default_rng([30000, SEED, 1 + 3 * j + i]))
            ax = axes[i, j]
            ax.plot(t, clean[seg], color="#9A9A9A", lw=0.9)
            ax.plot(t, S._stream(bad, np.arange(len(bad)))[seg, CHANNEL], color=COLOR[fault], lw=0.7, alpha=0.9)
            print(f"{fault} {LEVELS[i]}: {sev} = level {grid_index + 1}")
        axes[0, j].set_title(ps.LABEL[fault], fontweight="bold")
    for i, name in enumerate(LEVELS):
        axes[i, 0].set_ylabel(name)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    handles = [ps.plt.Line2D([], [], color="#9A9A9A", lw=1.2, label="Clean recording"),
               ps.plt.Line2D([], [], color="#444444", lw=1.2, label="With the fault, coloured by fault")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(h_pad=0.4, w_pad=0.6)
    ps.savefig(fig, os.path.join(out, "fig_signals"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/figures")
    main(ap.parse_args().out)
