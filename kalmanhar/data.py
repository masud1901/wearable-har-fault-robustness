"""UCI-HAR loading, subject-wise splits, normalisation and window-level corruptions.

Raw inertial signals: 9 channels (body acc, body gyro, total acc; x/y/z) x 128 samples
at 50 Hz, 6 activities. The official train/test split is subject-disjoint; the official
test subjects stay as test, and training subjects are split into train/validation per seed.
"""
import os

import numpy as np

from . import config as cfg

SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z",
           "body_gyro_x", "body_gyro_y", "body_gyro_z",
           "total_acc_x", "total_acc_y", "total_acc_z"]
CLASSES = ["walking", "walking_up", "walking_down", "sitting", "standing", "laying"]


def _load_split(root, split):
    xs = []
    for s in SIGNALS:
        p = os.path.join(root, split, "Inertial Signals", f"{s}_{split}.txt")
        xs.append(np.loadtxt(p))
    X = np.stack(xs, axis=-1).astype(np.float32)           # (N,128,9)
    y = np.loadtxt(os.path.join(root, split, f"y_{split}.txt")).astype(int) - 1
    subj = np.loadtxt(os.path.join(root, split, f"subject_{split}.txt")).astype(int)
    return X, y, subj


def load_uci(root):
    tr = _load_split(root, "train")
    te = _load_split(root, "test")
    X = np.concatenate((tr[0], te[0]))
    y = np.concatenate((tr[1], te[1]))
    subj = np.concatenate((tr[2], te[2]))
    official_test = np.unique(te[2])
    return X, y, subj, official_test, list(CLASSES)


def subject_split(subjects, seed, fixed_test=None):
    """Return train/validation/test subject ids with no overlap."""
    unique = np.unique(subjects)
    rng = np.random.default_rng(seed)
    if fixed_test is None:
        shuffled = rng.permutation(unique)
        ntest = max(1, round(0.2 * len(unique)))
        test = shuffled[:ntest]
        remaining = shuffled[ntest:]
        nval = max(1, round(0.2 * len(unique)))
        val = remaining[:nval]
        train = remaining[nval:]
    else:
        test = np.asarray(fixed_test)
        remaining = np.asarray([s for s in unique if s not in set(test)])
        shuffled = rng.permutation(remaining)
        nval = max(1, round(0.2 * len(unique)))
        val, train = shuffled[:nval], shuffled[nval:]
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("Subject split produced an empty partition")
    return train, val, test


def prepare_dataset(root, seed, dataset=None):
    """-> (data, class_names, metadata); data[k] = (X[N,T,C] normalised, y, subject)."""
    if dataset is None or dataset == "uci_har":
        X, y, subject, official_test, classes = load_uci(root)
    else:
        from . import datasets
        X, y, subject, official_test, classes = datasets.load_raw(dataset)
    train_s, val_s, test_s = subject_split(subject, seed, official_test)
    masks = {k: np.isin(subject, s) for k, s in
             (("train", train_s), ("val", val_s), ("test", test_s))}
    mean = X[masks["train"]].reshape(-1, X.shape[-1]).mean(0)
    std = X[masks["train"]].reshape(-1, X.shape[-1]).std(0) + 1e-6
    X = ((X - mean) / std).astype(np.float32)
    data = {k: (X[m], y[m], subject[m]) for k, m in masks.items()}
    metadata = {"mean": mean.tolist(), "std": std.tolist(),
                "train_subjects": np.asarray(train_s).tolist(),
                "validation_subjects": np.asarray(val_s).tolist(),
                "test_subjects": np.asarray(test_s).tolist()}
    return data, classes, metadata


def load(seed):
    return prepare_dataset(cfg.UCI_ROOT, seed, cfg.DATASET)


def load_official_split():
    """Official UCI split on normalised data: train = all 21 training subjects."""
    X, y, subject, official_test, classes = load_uci(cfg.UCI_ROOT)
    test_mask = np.isin(subject, official_test)
    mean = X[~test_mask].reshape(-1, X.shape[-1]).mean(0)
    std = X[~test_mask].reshape(-1, X.shape[-1]).std(0) + 1e-6
    X = ((X - mean) / std).astype(np.float32)
    return {"train": (X[~test_mask], y[~test_mask], subject[~test_mask]),
            "test": (X[test_mask], y[test_mask], subject[test_mask])}, classes


def corrupt_array(X, kind, severity, rng):
    """Create a corruption and observed mask. X is (N,T,C), mask same shape."""
    out = X.copy()
    mask = np.ones_like(out, dtype=np.float32)
    if kind == "awgn":
        out += rng.normal(size=X.shape).astype(np.float32) * 10 ** (-severity / 20)
    elif kind == "drift":
        n, t, c = X.shape
        f = rng.uniform(0.2, 1.2, (n, 1, c))
        phase = rng.uniform(0, 2 * np.pi, (n, 1, c))
        time = np.linspace(0, 1, t, dtype=np.float32)[None, :, None]
        out += severity * np.sin(2 * np.pi * f * time + phase).astype(np.float32)
    elif kind == "spikes":
        rate, magnitude = severity
        selected = rng.random(X.shape) < rate
        out += selected * rng.normal(size=X.shape).astype(np.float32) * magnitude
    elif kind == "dropout":
        frac = severity
        n, t, c = X.shape
        for i in range(n):
            for ch in range(c):
                length = max(1, round(t * frac))
                start = int(rng.integers(0, t - length + 1))
                out[i, start:start + length, ch] = 0.0
                mask[i, start:start + length, ch] = 0.0
    else:
        raise ValueError(f"Unknown corruption: {kind}")
    if kind != "dropout":
        mask.fill(1.0)
    return out.astype(np.float32), mask


def corrupt(X, kind, severity, seed, cond_index=0):
    """Corrupt a (N,T,C) array. Returns the corrupted signal only (no mask).

    The RNG depends on (seed, condition) only, so every preprocessing step and
    model sees the identical corrupted test set (paired comparisons).
    """
    if kind == "clean":
        return X.copy()
    rng = np.random.default_rng([10000, int(seed), int(cond_index)])
    noisy, _mask = corrupt_array(X, kind, severity, rng)   # mask deliberately discarded
    return noisy


def corrupt_val(X, seed):
    """Mixed mid-severity corruption of validation windows, for tuning only."""
    rng = np.random.default_rng([20000, int(seed)])
    parts = np.array_split(np.arange(len(X)), 4)
    out = X.copy()
    specs = (("awgn", 5.0), ("drift", 0.75), ("spikes", (.01, 3.0)), ("dropout", 0.15))
    for idx, (kind, sev) in zip(parts, specs):
        out[idx], _ = corrupt_array(X[idx], kind, sev, rng)
    return out


def snr_db(clean, processed):
    return float(10 * np.log10(np.sum(clean ** 2) / (np.sum((clean - processed) ** 2) + 1e-12)))
