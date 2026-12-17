"""Figure: what the corruptions look like, and what the matched filter recovers.

One continuous UCI-HAR test recording (stitched from overlapping windows), one channel, corrupted with
the same code and severities as the experiments (kalmanhar.stream.corrupt_stream) and filtered with
the tuned matched filter (configs/tuned/<dataset>.json). No training.

Rows 1-3: clean (grey) and corrupted (colour) at the mild, moderate and severe level.
Row 4: clean (grey) and the severe signal after the matched filter (colour).

Usage: python3 -m analysis.fig_signals --out report/paper_cvpr/fig
"""
import argparse
import json
import os

import numpy as np

from analysis import plot_style as ps
from kalmanhar import config as cfg, data as D, preprocess as pp, stream as S

FAULTS = ["awgn", "drift", "spikes", "dropout"]
MATCHED = {"awgn": "kalman_rts", "drift": "baseline", "spikes": "hampel", "dropout": "interpolate"}
COLOR = {"awgn": "#0072B2", "drift": "#D55E00", "spikes": "#009E73", "dropout": "#CC79A7"}
LEVELS = ["Mild", "Moderate", "Severe"]
AFTER = {"awgn": "RTS smoother", "drift": "median baseline removal", "spikes": "Hampel filter",
         "dropout": "gap interpolation"}


def pick_run(X, y, subj, activity=0):
    """The longest test run of one activity (default: walking). Returns its window indices."""
    run = S.find_runs(X, subj)
    best = max((np.flatnonzero(run == r) for r in np.unique(run)),
               key=lambda i: len(i) if (y[i] == activity).all() else -1)
    return best


def main(out, channel, seconds, seed):
    with open(os.path.join(cfg.ROOT, "configs", "tuned", f"{cfg.DATASET}.json")) as f:
        for name, p in json.load(f)["best"].items():
            cfg.PREP_PARAMS.setdefault(name, {}).update(p)
    data, classes, _ = D.load(seed)
    X, y, subj = data["test"]
    idx = pick_run(X, y, subj)
    Xr = X[idx]
    one_run = np.zeros(len(idx), int)
    T, fs = X.shape[1], cfg.FS
    clean = S._stream(Xr, np.arange(len(idx)))[:, channel]
    mid = len(clean) // 2
    n = int(seconds * fs)
    s0 = int(np.clip(mid - n // 2, 0, len(clean) - n))
    seg = slice(s0, s0 + n)
    t = np.arange(n) / fs

    ps.use()
    fig, axes = ps.plt.subplots(4, 4, figsize=(ps.TEXT, 4.3), sharex=True, sharey="col")
    for j, kind in enumerate(FAULTS):
        for i, sev in enumerate(cfg.SEVERITIES[kind]):
            rng = np.random.default_rng([30000, seed, 1 + 3 * j + i])
            Xc = S.corrupt_stream(Xr, one_run, kind, sev, rng)
            corr = S._stream(Xc, np.arange(len(idx)))[:, channel]
            ax = axes[i, j]
            ax.plot(t, clean[seg], color="#9A9A9A", lw=0.9, label="Clean")
            ax.plot(t, corr[seg], color=COLOR[kind], lw=0.7, alpha=0.9, label="Corrupted")
            if i == 2:
                filt = S._stream(pp.apply(MATCHED[kind], Xc), np.arange(len(idx)))[:, channel]
                ax = axes[3, j]
                ax.plot(t, clean[seg], color="#9A9A9A", lw=0.9, label="Clean")
                ax.plot(t, filt[seg], color=COLOR[kind], lw=0.8, label="Filtered")
                ax.set_title(f"After {AFTER[kind]}", fontsize=7, pad=2)
        axes[0, j].set_title(ps.LABEL[kind], fontweight="bold")
    for i, lab in enumerate(LEVELS + ["Severe,\nfiltered"]):
        axes[i, 0].set_ylabel(lab)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    act = classes[y[idx][0]]
    handles = [ps.plt.Line2D([], [], color="#9A9A9A", lw=1.2, label="Clean recording"),
               ps.plt.Line2D([], [], color="#444444", lw=1.2, label="Corrupted (rows 1-3) / filtered (row 4), coloured by fault")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), frameon=False)
    fig.tight_layout(h_pad=0.4, w_pad=0.6)
    path = os.path.join(out, "fig1_signals")
    ps.savefig(fig, path)
    print(f"wrote {path}.pdf/.png  (channel {D.SIGNALS[channel]}, test subject {subj[idx][0]}, activities: {act})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/paper_cvpr/fig")
    ap.add_argument("--channel", type=int, default=6, help="default: total_acc_x (keeps gravity)")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.out, a.channel, a.seconds, a.seed)
