"""PAMAP2 handedness: defences against a real, unplanned fault (docs/predictions_pamap2_handedness.md, frozen).

Variants (1D-CNN, same run): none, mag_hand, mag_all, aug_flip, aug_rot. Transforms act on physical units:
the training normalisation is undone, the transform applied, and the result normalised again with
training statistics. Writes hand_seed<s>.csv (seed, variant, subject, accuracy, macro_f1).

    KALMANHAR_DATASET=pamap2 python3 -m experiments.run_handedness --out-dir results_handedness
"""
import argparse
import csv
import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from kalmanhar import config as cfg, data as D, kalman_layers as kf, metrics

HAND_ACC, HAND_GYR = [0, 1, 2], [3, 4, 5]
IMUS = [([0, 1, 2], [3, 4, 5]), ([6, 7, 8], [9, 10, 11]), ([12, 13, 14], [15, 16, 17])]
VARIANTS = ["none", "mag_hand", "mag_all", "aug_flip", "aug_rot"]


class Physical:
    """Undo / redo the per-channel training normalisation."""
    def __init__(self, meta):
        self.mean = np.asarray(meta["mean"], np.float32)
        self.std = np.asarray(meta["std"], np.float32)

    def raw(self, X):
        return X * self.std + self.mean

    def norm(self, X):
        return ((X - self.mean) / self.std).astype(np.float32)


def magnitude_transform(phys, Xtr, imus):
    """Replace the listed IMUs' acc and gyro triplets by their norms; norms are standardised with train stats."""
    def mags(X):
        R = phys.raw(X)
        cols, keep = [], np.ones(X.shape[-1], bool)
        for acc, gyr in imus:
            cols += [np.linalg.norm(R[..., acc], axis=-1), np.linalg.norm(R[..., gyr], axis=-1)]
            keep[acc + gyr] = False
        return np.stack(cols, -1), keep
    Mtr, _ = mags(Xtr)
    mu, sd = Mtr.reshape(-1, Mtr.shape[-1]).mean(0), Mtr.reshape(-1, Mtr.shape[-1]).std(0) + 1e-6

    def fn(X):
        M, keep = mags(X)
        return np.concatenate([((M - mu) / sd).astype(np.float32), X[..., keep]], -1)
    return fn


def flip_augment(phys, X):
    def augment(rng):
        R = phys.raw(X).copy()
        s = np.where(rng.random((len(X), 1, 3)) < 0.5, -1.0, 1.0).astype(np.float32)
        R[..., HAND_ACC] *= s
        R[..., HAND_GYR] *= s
        return phys.norm(R)
    return augment


def rot_augment(phys, X, seed):
    def augment(rng):
        R = phys.raw(X).copy()
        M = Rotation.random(len(X), random_state=int(rng.integers(0, 2**31 - 1))).as_matrix().astype(np.float32)
        R[..., HAND_ACC] = np.einsum("nij,ntj->nti", M, R[..., HAND_ACC])
        R[..., HAND_GYR] = np.einsum("nij,ntj->nti", M, R[..., HAND_GYR])
        return phys.norm(R)
    return augment


def run_seed(seed, epochs, device):
    data, names, meta = D.load(seed)
    phys = Physical(meta)
    Xtr = data["train"][0]
    Xte, yte, ste = data["test"]
    K = len(names)
    rows = []
    for v in VARIANTS:
        transform, augment = None, None
        if v == "mag_hand":
            transform = magnitude_transform(phys, Xtr, IMUS[:1])
        elif v == "mag_all":
            transform = magnitude_transform(phys, Xtr, IMUS)
        elif v == "aug_flip":
            augment = flip_augment(phys, Xtr)
        elif v == "aug_rot":
            augment = rot_augment(phys, Xtr, seed)
        C = transform(Xtr[:2]).shape[-1] if transform else Xtr.shape[-1]
        m, val = kf.fit_kf(kf.KFCNN(C, K, "none"), data, device, seed, epochs=epochs, tag=f"hand {v}",
                           augment=augment, transform=transform)
        pred = kf.predict(m, transform(Xte) if transform else Xte, ste, device)
        for sid, acc, f1 in metrics.subject_metrics(yte, pred, ste, K):
            rows.append({"seed": seed, "variant": v, "subject": sid, "accuracy": acc, "macro_f1": f1})
        per = {r["subject"]: round(r["accuracy"], 3) for r in rows if r["variant"] == v}
        print(f"  seed {seed} {v:9s} val={val:.4f} per subject {per}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=cfg.TRAIN["epochs"])
    ap.add_argument("--out-dir", default="results_handedness")
    a = ap.parse_args()
    assert cfg.DATASET == "pamap2", "set KALMANHAR_DATASET=pamap2"
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in a.seeds:
        path = os.path.join(a.out_dir, f"hand_seed{seed}.csv")
        if os.path.exists(path):
            continue
        rows = run_seed(seed, a.epochs, device)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
