"""Central configuration: corruption grid, preprocessing hyper-parameters, training."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UCI_ROOT = os.environ.get("KALMANHAR_DATA", os.path.join(ROOT, "data", "UCI HAR Dataset"))
OUT_DIR = os.path.join(ROOT, "results")
DATASETS = ["uci_har", "motionsense", "wisdm", "pamap2"]
FS_TABLE = {"uci_har": 50.0, "motionsense": 50.0, "wisdm": 20.0, "pamap2": 50.0}   # Hz
DATASET = os.environ.get("KALMANHAR_DATASET", "uci_har")
FS = FS_TABLE[DATASET]         # sampling rate (Hz) of the active dataset
SIZE = os.environ.get("KALMANHAR_SIZE", "small")   # "small" (15-25K params) or "full" (original models)
SEEDS = [0, 1, 2, 3, 4]

# Corruption types and three severities each.
# "dropout" = missing samples: zero-filled, and NO mask is given to any method.
SEVERITIES = {
    "awgn": (15.0, 5.0, 0.0),                       # SNR in dB (normalised units)
    "drift": (0.25, 0.75, 1.5),                     # sinusoid amplitude (std units)
    "spikes": ((.002, 2.0), (.01, 3.0), (.03, 4.0)),  # (rate, magnitude)
    "dropout": (0.05, 0.15, 0.30),                  # fraction of window lost per channel
}
CONDITIONS = [("clean", 0)] + [(k, s) for k, ss in SEVERITIES.items() for s in ss]

# Exactly three preprocessing steps (Kalman has two sub-variants) + no-filter baseline.
PREPS_CORE = ["none", "butterworth", "kalman_fixed", "kalman_adaptive", "wavelet"]
# Filters matched to drift / spikes / gaps, a classical cleaning chain, and stronger Kalman models.
PREPS_EXTRA = ["highpass", "bandpass", "detrend", "baseline", "hampel", "interpolate", "dsp_chain",
               "kalman_bias", "kalman_cv", "kalman_gap", "kalman_rts"]
PREPS = PREPS_CORE + PREPS_EXTRA
MODELS = ["rf", "cnn", "cnn_lstm"]

# Defaults; load_tuned() overrides them with values chosen on validation subjects.
PREP_PARAMS = {
    "butterworth": {"cutoff": 10.0, "order": 4},
    "kalman_fixed": {"q": 0.05, "r": 0.5},
    "kalman_adaptive": {"q": 0.05, "alpha": 1.0, "gate": 4.0},
    "wavelet": {"wavelet": "db4", "level": 2, "thr_scale": 1.0},
    "highpass": {"cutoff": 0.3, "order": 2},
    "bandpass": {"low": 0.3, "order": 2},
    "detrend": {"order": 1, "keep_mean": True},
    "baseline": {"size": 65, "keep_mean": True},
    "hampel": {"k": 3, "n_sigmas": 3.0},
    "interpolate": {},
    "dsp_chain": {},
    "kalman_bias": {"q_d": 1e-3, "rho": 0.95, "alpha": 1.0, "gate": 4.0, "keep_mean": True},
    "kalman_cv": {"q": 0.1, "alpha": 1.0, "gate": 4.0},
    "kalman_gap": {"q": 0.2, "alpha": 1.0, "gate": 4.0},
    "kalman_rts": {"q": 0.2, "alpha": 1.0, "gate": 4.0},
}

# Reduced set (clean + the severe level of each corruption) for smoke tests (`run_all.py --quick`).
QUICK_CONDITIONS = [("clean", 0), ("awgn", 0.0), ("drift", 1.5), ("spikes", (.03, 4.0)), ("dropout", 0.30)]

TRAIN_BY_SIZE = {"small": {"epochs": 15, "batch_size": 128, "lr": 2e-3},
                 "full": {"epochs": 30, "batch_size": 64, "lr": 1e-3}}
TRAIN = dict(TRAIN_BY_SIZE[SIZE])


def set_dataset(name):
    """Select the active dataset (sets the sampling rate used by filters and features)."""
    global DATASET, FS
    if name not in FS_TABLE:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    DATASET = name
    FS = FS_TABLE[name]
    return name


def condition_name(kind, severity):
    return "clean" if kind == "clean" else f"{kind}_{severity}"


def load_tuned(out_dir=None):
    """Load tuned preprocessing parameters. Looks in <out_dir>/tuned_params.json first
    (written by experiments/tune_preprocess.py), then configs/tuned_params.json."""
    candidates = ([os.path.join(out_dir, "tuned_params.json")] if out_dir else []) + \
        [os.path.join(ROOT, "configs", "tuned_params.json")]
    for path in candidates:
        if os.path.exists(path):
            with open(path) as f:
                for name, p in json.load(f)["best"].items():
                    PREP_PARAMS[name].update(p)
            return path
    return None
