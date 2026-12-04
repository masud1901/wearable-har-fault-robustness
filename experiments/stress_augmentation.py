"""Corruption sampling shared by the wearable stress experiment."""

import numpy as np

from kalmanhar import stream as S


KINDS = ("awgn", "drift", "spikes", "dropout")
MIXED_SPECS = {
    "awgn": 5.0,
    "drift": 0.75,
    "spikes": (0.01, 3.0),
    "dropout": 0.15,
}


def draw_severity(kind, rng):
    """Draw a training severity for one of the four stress faults."""
    return {
        "awgn": lambda: float(rng.uniform(0, 15)),
        "drift": lambda: float(rng.uniform(0.15, 1.25)),
        "spikes": lambda: (float(rng.uniform(0.002, 0.025)), float(rng.uniform(1, 4))),
        "dropout": lambda: float(rng.uniform(0.05, 0.3)),
    }[kind]()


def make_augment(X, run_id, kinds=KINDS, p_clean=0.2):
    """Return an augmenter that corrupts whole reconstructed runs, leaving some clean."""
    idxs = [np.flatnonzero(run_id == run) for run in np.unique(run_id)]

    def augment(rng):
        out = X.copy()
        for idx in idxs:
            if rng.random() < p_clean:
                continue
            kind = kinds[int(rng.integers(0, len(kinds)))]
            out[idx] = S.corrupt_stream(X[idx], np.zeros(len(idx), int), kind, draw_severity(kind, rng), rng)
        return out

    return augment


def mixed_validation(X, run_id, seed, kinds=KINDS):
    """Corrupt validation runs at fixed mid-level severity, cycling through fault types."""
    rng = np.random.default_rng([40000, int(seed)])
    out = X.copy()
    for index, run in enumerate(np.unique(run_id)):
        selected = run_id == run
        kind = kinds[index % len(kinds)]
        out[selected] = S.corrupt_stream(
            X[selected], np.zeros(selected.sum(), int), kind, MIXED_SPECS[kind], rng
        )
    return out
