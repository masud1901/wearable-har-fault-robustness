"""Dataset loaders: UCI-HAR, MotionSense, WISDM and PAMAP2 behind one interface.

Every loader returns ``(X, y, subject, test_subjects, class_names)`` with windows in time order,
exactly like ``data.load_uci``: windows are (T, C) with 50% overlap inside continuous, label-pure
recordings, consecutive windows of a recording are adjacent in the array, and windows from
different recordings never overlap. This keeps stream reconstruction (``stream.find_runs``) and
every experiment dataset-agnostic.

Test subjects are fixed per dataset (UCI-HAR: the official split; others: every third subject in
sorted order); validation subjects are drawn per seed from the remaining subjects by
``data.subject_split``.
"""
import glob
import os
import re

import numpy as np

from . import config as cfg

NAMES = ("uci_har", "motionsense", "wisdm", "pamap2")

# sampling rate (Hz after loading), window length (samples), channels
SPEC = {
    "uci_har": dict(fs=50.0, window=128, channels=9),
    "motionsense": dict(fs=50.0, window=128, channels=9),
    "wisdm": dict(fs=20.0, window=64, channels=3),
    "pamap2": dict(fs=50.0, window=128, channels=18),
}

MOTIONSENSE_CLASSES = ["downstairs", "upstairs", "walking", "jogging", "standing", "sitting"]
MOTIONSENSE_PREFIX = {"dws": 0, "ups": 1, "wlk": 2, "jog": 3, "std": 4, "sit": 5}
WISDM_CLASSES = ["walking", "jogging", "upstairs", "downstairs", "sitting", "standing"]
PAMAP2_ACTIVITIES = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
PAMAP2_CLASSES = ["lying", "sitting", "standing", "walking", "running", "cycling", "nordic_walking",
                  "ascending_stairs", "descending_stairs", "vacuum_cleaning", "ironing", "rope_jumping"]


def data_dir():
    return os.environ.get("KALMANHAR_DATA_DIR", os.path.join(cfg.ROOT, "data"))


def window_runs(runs, window):
    """Cut label-pure continuous runs into 50%-overlap windows.

    runs: list of dicts(subject:int, label:int, X:(L,C) float32). Returns X, y, subject in time order.
    Runs shorter than one window are dropped.
    """
    stride = window // 2
    xs, ys, ss = [], [], []
    for r in runs:
        S = r["X"]
        if len(S) < window:
            continue
        starts = range(0, len(S) - window + 1, stride)
        for s0 in starts:
            xs.append(S[s0:s0 + window])
            ys.append(r["label"])
            ss.append(r["subject"])
    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=int), np.asarray(ss, dtype=int)


def fixed_test_subjects(subjects):
    u = np.sort(np.unique(subjects))
    return u[1::3]


def _split_runs(labels, subjects, X, breaks=None):
    """Group consecutive samples with the same (subject, label) (and no break) into runs."""
    change = np.ones(len(labels), dtype=bool)
    change[1:] = (labels[1:] != labels[:-1]) | (subjects[1:] != subjects[:-1])
    if breaks is not None:
        change[1:] |= breaks[1:]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(labels))
    return [dict(subject=int(subjects[a]), label=int(labels[a]), X=X[a:b].astype(np.float32))
            for a, b in zip(starts, ends)]


# --------------------------------------------------------------------------- UCI-HAR
def load_uci_har(root=None):
    from . import data as D
    return D.load_uci(root or cfg.UCI_ROOT)


# --------------------------------------------------------------------------- MotionSense
def load_motionsense(root=None):
    """24 subjects, 6 activities, iPhone 6s in the trouser pocket, 50 Hz.
    Channels: userAcceleration (3), rotationRate (3), gravity (3)."""
    root = root or os.path.join(data_dir(), "motionsense", "A_DeviceMotion_data")
    cols = ["userAcceleration.x", "userAcceleration.y", "userAcceleration.z",
            "rotationRate.x", "rotationRate.y", "rotationRate.z",
            "gravity.x", "gravity.y", "gravity.z"]
    import pandas as pd
    runs = []
    for folder in sorted(glob.glob(os.path.join(root, "*_*"))):
        prefix = os.path.basename(folder).split("_")[0]
        if prefix not in MOTIONSENSE_PREFIX or not os.path.isdir(folder):
            continue
        for path in sorted(glob.glob(os.path.join(folder, "sub_*.csv")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0])):
            subj = int(re.findall(r"\d+", os.path.basename(path))[0])
            df = pd.read_csv(path)
            runs.append(dict(subject=subj, label=MOTIONSENSE_PREFIX[prefix], X=df[cols].to_numpy(np.float32)))
    runs.sort(key=lambda r: (r["subject"], r["label"]))
    X, y, s = window_runs(runs, SPEC["motionsense"]["window"])
    return X, y, s, fixed_test_subjects(s), list(MOTIONSENSE_CLASSES)


# --------------------------------------------------------------------------- WISDM
def load_wisdm(root=None):
    """WISDM v1.1: 36 users, 6 activities, phone accelerometer, ~20 Hz (3 channels)."""
    root = root or os.path.join(data_dir(), "wisdm", "WISDM_ar_v1.1")
    path = os.path.join(root, "WISDM_ar_v1.1_raw.txt")
    code = {n: i for i, n in enumerate(["Walking", "Jogging", "Upstairs", "Downstairs", "Sitting", "Standing"])}
    users, labels, stamps, vals = [], [], [], []
    with open(path) as f:
        for line in f:
            for rec in line.strip().split(";"):
                parts = rec.strip().split(",")
                if len(parts) != 6 or parts[1] not in code:
                    continue
                try:
                    u, ts = int(parts[0]), int(parts[2])
                    v = [float(parts[3]), float(parts[4]), float(parts[5])]
                except ValueError:
                    continue
                users.append(u); labels.append(code[parts[1]]); stamps.append(ts); vals.append(v)
    users, labels, stamps = np.asarray(users), np.asarray(labels), np.asarray(stamps)
    vals = np.asarray(vals, dtype=np.float32)
    keep = stamps != 0                                           # drop the dataset's timestamp-0 glitches
    users, labels, stamps, vals = users[keep], labels[keep], stamps[keep], vals[keep]
    gap = np.zeros(len(users), dtype=bool)
    gap[1:] = np.abs(np.diff(stamps)) > 1_000_000_000            # > 1 s between samples: new recording
    runs = _split_runs(labels, users, vals, breaks=gap)
    X, y, s = window_runs(runs, SPEC["wisdm"]["window"])
    return X, y, s, fixed_test_subjects(s), list(WISDM_CLASSES)


# --------------------------------------------------------------------------- PAMAP2
def load_pamap2(root=None):
    """PAMAP2 protocol files (9 subjects, 12 activities). Channels: for each of the hand, chest and
    ankle IMUs, the +-16 g accelerometer and the gyroscope (18 channels); resampled 100 Hz -> 50 Hz."""
    from scipy.signal import decimate
    root = root or os.path.join(data_dir(), "pamap2", "PAMAP2_Dataset", "Protocol")
    act_map = {a: i for i, a in enumerate(PAMAP2_ACTIVITIES)}
    chans = []
    for base in (3, 20, 37):                                     # hand, chest, ankle IMU blocks
        chans += [base + 1, base + 2, base + 3, base + 7, base + 8, base + 9]
    runs = []
    for path in sorted(glob.glob(os.path.join(root, "subject*.dat"))):
        subj = int(re.findall(r"\d+", os.path.basename(path))[0])
        A = np.loadtxt(path)
        lab = A[:, 1].astype(int)
        keep = np.isin(lab, PAMAP2_ACTIVITIES)
        sig = A[:, chans]
        # fill NaNs per column by linear interpolation over time
        idx = np.arange(len(sig))
        for c in range(sig.shape[1]):
            bad = np.isnan(sig[:, c])
            if bad.any() and (~bad).any():
                sig[bad, c] = np.interp(idx[bad], idx[~bad], sig[~bad, c])
        labels = np.where(keep, lab, -1)
        change = np.ones(len(labels), dtype=bool)
        change[1:] = labels[1:] != labels[:-1]
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], len(labels))
        for a, b in zip(starts, ends):
            if labels[a] < 0 or b - a < 2 * SPEC["pamap2"]["window"]:
                continue
            seg = decimate(sig[a:b], 2, axis=0, zero_phase=True)
            runs.append(dict(subject=subj, label=act_map[int(labels[a])], X=seg.astype(np.float32)))
    X, y, s = window_runs(runs, SPEC["pamap2"]["window"])
    return X, y, s, fixed_test_subjects(s), list(PAMAP2_CLASSES)


LOADERS = {"uci_har": load_uci_har, "motionsense": load_motionsense, "wisdm": load_wisdm, "pamap2": load_pamap2}


def load_raw(name):
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name!r}; choose from {NAMES}")
    cache = os.environ.get("KALMANHAR_CACHE")                    # parsing the text files is slow (PAMAP2)
    if not cache:
        return LOADERS[name]()
    path = os.path.join(cache, f"{name}_raw.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["X"], z["y"], z["subject"], z["test"], [str(c) for c in z["classes"]]
    X, y, subject, test, classes = LOADERS[name]()
    os.makedirs(cache, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.npz"
    np.savez(tmp, X=X, y=y, subject=subject, test=test, classes=np.array(classes))
    os.replace(tmp, path)                                        # parallel jobs never see a partial file
    return X, y, subject, test, classes
