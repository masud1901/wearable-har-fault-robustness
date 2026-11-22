"""Handcrafted time + frequency features for the Random Forest.

Computed from the (possibly corrupted / preprocessed) window, never from the
dataset's precomputed 561 features (those exist only for clean signals).
"""
import numpy as np
from scipy.stats import kurtosis, skew

from . import config as cfg

BANDS = ((0.0, 1.0), (1.0, 3.0), (3.0, 8.0), (8.0, 25.0))     # Hz
# (x, y, z) triplets of consecutive channels are built per dataset in extract()


def extract(X):
    """X: (N, T, C) -> (N, F) float32."""
    N, T, C = X.shape
    feats = []
    mean = X.mean(1)
    std = X.std(1)
    med = np.median(X, axis=1)
    feats += [mean, std, X.min(1), X.max(1),
              np.median(np.abs(X - med[:, None, :]), axis=1),               # MAD
              np.percentile(X, 75, axis=1) - np.percentile(X, 25, axis=1),  # IQR
              (X ** 2).mean(1),                                             # energy
              skew(X, axis=1), kurtosis(X, axis=1)]
    centred = X - mean[:, None, :]
    feats.append((np.diff(np.signbit(centred).astype(np.int8), axis=1) != 0).mean(1))  # mean-crossing rate
    spec = np.abs(np.fft.rfft(centred, axis=1)) ** 2                        # (N, T/2+1, C)
    freqs = np.fft.rfftfreq(T, d=1.0 / cfg.FS)
    total = spec.sum(1) + 1e-12
    feats.append(freqs[1:][np.argmax(spec[:, 1:, :], axis=1)])              # dominant frequency
    for lo, hi in BANDS:
        sel = (freqs >= lo) & (freqs < hi + (1e-9 if hi >= freqs[-1] else 0))
        feats.append(spec[:, sel, :].sum(1) / total)
    p = spec / total[:, None, :]
    feats.append(-(p * np.log(p + 1e-12)).sum(1))                           # spectral entropy
    cols = [f.astype(np.float32) for f in feats]                            # each (N, C)
    out = [np.concatenate(cols, axis=1)]
    for g in [(k, k + 1, k + 2) for k in range(0, C - C % 3, 3)]:           # SMA + axis correlations per triplet
        out.append(np.abs(X[:, :, g]).sum(2).mean(1, keepdims=True))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            a, b = centred[:, :, g[i]], centred[:, :, g[j]]
            out.append(((a * b).mean(1) / (a.std(1) * b.std(1) + 1e-8))[:, None])
    return np.nan_to_num(np.concatenate(out, axis=1)).astype(np.float32)
