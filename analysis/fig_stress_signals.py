"""Figure of the stress-test paper: what each injected fault looks like on a real walking signal.

Same look, recording and random draws as rows 1-3 of analysis/fig_signals.py (the earlier paper's figure), without its
filtered row because the stress test has no filters. Mild, moderate and severe are config.SEVERITIES, which are all
among the nine tested levels. Needs the UCI-HAR data (KALMANHAR_DATA).

    python3 -m analysis.fig_stress_signals
"""
import argparse
import os

import numpy as np

from analysis import plot_style as ps
from analysis.fig_signals import COLOR, FAULTS, LEVELS, pick_run
from experiments.run_breakdown import GRIDS
from kalmanhar import config as cfg, data as D, stream as S

CHANNEL, SECONDS, SEED = 6, 6, 0                  # total acceleration, x axis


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
        for i, sev in enumerate(cfg.SEVERITIES[fault]):
            sev_grid = tuple(sev) if fault == "spikes" else sev
            assert sev_grid in GRIDS[fault], (fault, sev)
            bad = S.corrupt_stream(W, one_run, fault, sev, np.random.default_rng([30000, SEED, 1 + 3 * j + i]))
            ax = axes[i, j]
            ax.plot(t, clean[seg], color="#9A9A9A", lw=0.9)
            ax.plot(t, S._stream(bad, np.arange(len(bad)))[seg, CHANNEL], color=COLOR[fault], lw=0.7, alpha=0.9)
            print(f"{fault} {LEVELS[i]}: {sev} = level {GRIDS[fault].index(sev_grid) + 1}")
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
    ap.add_argument("--out", default="report/paper_stress/figures")
    main(ap.parse_args().out)
