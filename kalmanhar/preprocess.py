"""The three preprocessing steps (plus a no-filter baseline).

All functions take and return float32 arrays of shape (N, T, C) and use only
the corrupted window: no clean signal, label, mask or severity.
"""
import numpy as np
import pywt
from scipy.signal import butter, filtfilt

from . import config as cfg


def _kalman_batch(z, R, Q, gate_thresh=None):
    """Random-walk Kalman filter over (N,T,C) signals, vectorised over N and C.

    K = P_pred / (P_pred + R_t); x = x_pred + K (z_t - x_pred). If gate_thresh is set,
    measurements whose normalised innovation exceeds it are skipped (K = 0).
    R is the per-sample measurement variance (N,T,C); Q the process variance.
    """
    N, T, C = z.shape
    x = np.empty_like(z, np.float32)
    x_prev, P_prev = z[:, 0].copy(), R[:, 0].copy()
    x[:, 0] = x_prev
    for t in range(1, T):
        P_pred = P_prev + Q
        S = P_pred + R[:, t]
        if gate_thresh is not None:
            innov = np.abs(z[:, t] - x_prev) / np.sqrt(S + 1e-8)
            K = np.where(innov <= gate_thresh, P_pred / S, 0.0)
        else:
            K = P_pred / S
        x_prev = x_prev + K * (z[:, t] - x_prev)
        P_prev = (1.0 - K) * P_pred
        x[:, t] = x_prev
    return x


def none(X, **_):
    return X.astype(np.float32, copy=True)


def butterworth(X, cutoff=10.0, order=4, fs=None, **_):
    """Zero-phase (offline) low-pass along time. The cutoff (Hz) is clipped below Nyquist."""
    fs = fs or cfg.FS
    b, a = butter(order, min(cutoff / (fs / 2.0), 0.95), btype="low")
    return filtfilt(b, a, X, axis=1).astype(np.float32)


def blind_noise_std(X):
    """Per-window, per-channel noise std from the MAD of first differences.

    Uses only the observed window. For white noise, diff has std sqrt(2)*sigma.
    """
    d = np.diff(X, axis=1)
    mad = np.median(np.abs(d - np.median(d, axis=1, keepdims=True)), axis=1)
    return (mad / 0.6745 / np.sqrt(2.0)).astype(np.float32)        # (N, C)


def kalman_fixed(X, q=0.05, r=0.5, **_):
    """Random-walk Kalman filter with one global (Q, R); noise-agnostic gain."""
    R = np.full_like(X, r, dtype=np.float32)
    return _kalman_batch(X.astype(np.float32), R, q, None)


def kalman_adaptive(X, q=0.05, alpha=1.0, gate=4.0, **_):
    """Random-walk Kalman filter with a blind per-window R and innovation gate."""
    sigma = blind_noise_std(X)
    R = np.broadcast_to(((alpha * sigma) ** 2 + 1e-4)[:, None, :], X.shape).astype(np.float32)
    return _kalman_batch(X.astype(np.float32), R, q, gate)


def wavelet(X, wavelet="db4", level=2, thr_scale=1.0, **_):
    """Soft-threshold wavelet shrinkage, universal threshold, vectorised."""
    T = X.shape[1]
    coeffs = pywt.wavedec(X, wavelet, level=level, axis=1)
    sigma = np.median(np.abs(coeffs[-1]), axis=1) / 0.6745 + 1e-8   # (N, C)
    thr = thr_scale * sigma * np.sqrt(2.0 * np.log(T))
    out = [coeffs[0]]
    for cd in coeffs[1:]:
        out.append(np.sign(cd) * np.maximum(np.abs(cd) - thr[:, None, :], 0.0))
    rec = pywt.waverec(out, wavelet, axis=1)[:, :T]
    return rec.astype(np.float32)


_FUNCS = {"none": none, "butterworth": butterworth, "kalman_fixed": kalman_fixed,
          "kalman_adaptive": kalman_adaptive, "wavelet": wavelet}


def apply(name, X, params=None):
    p = dict(cfg.PREP_PARAMS.get(name, {}))
    p.update(params or {})
    return _FUNCS[name](X, **p)
