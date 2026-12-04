"""Shared configuration for the wearable sensor stress study."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UCI_ROOT = os.environ.get("KALMANHAR_DATA", os.path.join(ROOT, "data", "UCI HAR Dataset"))

DATASETS = ["uci_har", "motionsense", "wisdm", "pamap2"]
FS_TABLE = {"uci_har": 50.0, "motionsense": 50.0, "wisdm": 20.0, "pamap2": 50.0}
DATASET = os.environ.get("KALMANHAR_DATASET", "uci_har")
FS = FS_TABLE[DATASET]

SIZE = os.environ.get("KALMANHAR_SIZE", "small")
SEEDS = [0, 1, 2, 3, 4]
TRAIN_BY_SIZE = {
    "small": {"epochs": 15, "batch_size": 128, "lr": 2e-3},
    "full": {"epochs": 30, "batch_size": 64, "lr": 1e-3},
}
TRAIN = dict(TRAIN_BY_SIZE[SIZE])


def set_dataset(name):
    """Select a supported dataset and update its sampling rate."""
    global DATASET, FS
    if name not in FS_TABLE:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    DATASET = name
    FS = FS_TABLE[name]
    return name
