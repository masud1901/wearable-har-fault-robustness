"""Shared figure style for the paper and the per-dataset analysis figures.

Figures are created at their printed size (IEEE two-column: 3.5 in column, 7.16 in text width)
so fonts are never scaled. Accuracy is always shown in percent, deltas in percentage points.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

COL = 3.5     # IEEE column width (in)
TEXT = 7.16   # IEEE text width (in)

# Colour-blind-safe (Okabe-Ito based). Kalman family = warm, non-Kalman = cool / neutral.
PREP_COLOR = {"none": "#4D4D4D", "butterworth": "#0072B2", "wavelet": "#009E73",
              "kalman_fixed": "#E69F00", "kalman_adaptive": "#D55E00",
              # matched filters (cool / green family)
              "highpass": "#56B4E9", "bandpass": "#1F3A93", "detrend": "#4DAF4A", "baseline": "#8DD3C7",
              "hampel": "#7570B3", "interpolate": "#A6761D", "dsp_chain": "#111111",
              # stronger Kalman models (warm family)
              "kalman_bias": "#CC79A7", "kalman_cv": "#B8860B", "kalman_gap": "#A0522D", "kalman_rts": "#FF7F50"}
DATASET_COLOR = {"uci_har": "#0072B2", "motionsense": "#D55E00", "wisdm": "#009E73", "pamap2": "#CC79A7"}
FAMILY_COLOR = {"Kalman": "#D55E00", "non-Kalman": "#0072B2"}

LABEL = {"none": "None", "butterworth": "Butterworth", "kalman_fixed": "Kalman (fixed)",
         "kalman_adaptive": "Kalman (adaptive)", "wavelet": "Wavelet",
         "highpass": "Highpass", "bandpass": "Bandpass", "detrend": "Detrend", "baseline": "Median baseline",
         "hampel": "Hampel", "interpolate": "Gap interpolation", "dsp_chain": "DSP chain",
         "kalman_bias": "Kalman (bias state)", "kalman_cv": "Kalman (const. velocity)",
         "kalman_gap": "Kalman (gap-aware)", "kalman_rts": "Kalman (RTS smoother)",
         "rf": "Random Forest", "cnn": "1D-CNN", "cnn_lstm": "CNN-LSTM", "transformer": "Transformer",
         "awgn": "Gaussian noise", "drift": "Baseline drift", "spikes": "Spikes",
         "dropout": "Missing samples", "clean": "Clean", "all_corrupted": "All corrupted",
         "uci_har": "UCI-HAR", "motionsense": "MotionSense", "wisdm": "WISDM", "pamap2": "PAMAP2"}
CORRUPTIONS = ["awgn", "drift", "spikes", "dropout"]
PREPS = ["none", "butterworth", "wavelet", "kalman_fixed", "kalman_adaptive"]
DATASETS = ["uci_har", "motionsense", "wisdm", "pamap2"]
LEVELS = ["clean", "mild", "moderate", "severe"]

DIVERGING = LinearSegmentedColormap.from_list(
    "delta", ["#B2182B", "#EF8A62", "#FDDBC7", "#F7F7F7", "#D1E5F0", "#67A9CF", "#2166AC"])


def use():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "axes.edgecolor": "#333333",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E5E5E5", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "axes.titlepad": 3, "axes.labelpad": 2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "lines.linewidth": 1.1, "lines.markersize": 3,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.2,
        "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def savefig(fig, path_no_ext, png=True):
    """Write <path>.pdf (vector) and <path>.png (300 dpi)."""
    os.makedirs(os.path.dirname(path_no_ext) or ".", exist_ok=True)
    fig.savefig(path_no_ext + ".pdf")
    if png:
        fig.savefig(path_no_ext + ".png")
    plt.close(fig)


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, f"({s})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")


def delta_norm(vmax):
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
