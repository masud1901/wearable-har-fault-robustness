"""Signal-level preprocessing: smoothers, filters matched to drift, spikes and gaps, and Kalman models.

All functions take and return float32 arrays of shape (N, T, C) and use only
the corrupted window: no clean signal, label, mask or severity.
"""
import numpy as np
import pywt
from scipy.ndimage import median_filter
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


# ---------------------------------------------------------------- filters matched to drift, spikes, gaps
def highpass(X, cutoff=0.3, order=2, fs=None, **_):
    """Zero-phase Butterworth high-pass: removes slow drift (and the gravity offset)."""
    fs = fs or cfg.FS
    b, a = butter(order, max(cutoff / (fs / 2.0), 1e-3), btype="high")
    return filtfilt(b, a, X, axis=1).astype(np.float32)


def bandpass(X, low=0.3, high=None, order=2, fs=None, **_):
    """High-pass at `low` followed by the tuned low-pass (cutoff `high`, default: the Butterworth cutoff)."""
    high = high or cfg.PREP_PARAMS["butterworth"]["cutoff"]
    return butterworth(highpass(X, low, order, fs), high, 4, fs)


def detrend(X, order=1, keep_mean=True, **_):
    """Remove a least-squares polynomial trend per window and channel; optionally keep the window mean."""
    T = X.shape[1]
    t = np.linspace(-1.0, 1.0, T)
    V = np.stack([t ** k for k in range(order + 1)], axis=1)                 # (T, k)
    coef = np.einsum("kt,ntc->nkc", np.linalg.pinv(V), X)
    out = X - np.einsum("tk,nkc->ntc", V, coef)
    if keep_mean:
        out = out + X.mean(axis=1, keepdims=True)
    return out.astype(np.float32)


def baseline(X, size=65, keep_mean=True, **_):
    """Subtract a running-median baseline (long kernel) per channel; optionally keep the window mean."""
    base = median_filter(X, size=(1, int(size), 1), mode="nearest")
    out = X - base
    if keep_mean:
        out = out + X.mean(axis=1, keepdims=True)
    return out.astype(np.float32)


def hampel(X, k=3, n_sigmas=3.0, **_):
    """Hampel filter: replace samples further than n_sigmas robust stds from the local median."""
    med = median_filter(X, size=(1, 2 * int(k) + 1, 1), mode="nearest")
    mad = 1.4826 * median_filter(np.abs(X - med), size=(1, 2 * int(k) + 1, 1), mode="nearest")
    out = np.where(np.abs(X - med) > n_sigmas * mad + 1e-6, med, X)
    return out.astype(np.float32)


def gap_mask(X):
    """Missing samples are zero-filled by the sensor model; exact zeros do not occur in normalised data."""
    return X == 0.0


def interpolate(X, **_):
    """Linear interpolation across detected gaps (exact-zero samples), per window and channel."""
    out = X.astype(np.float32, copy=True)
    m = gap_mask(out)
    if not m.any():
        return out
    t = np.arange(X.shape[1])
    for n, c in zip(*np.nonzero(m.any(axis=1))):
        gap = m[n, :, c]
        if (~gap).sum() >= 2:
            out[n, gap, c] = np.interp(t[gap], t[~gap], out[n, ~gap, c])
    return out


def dsp_chain(X, **_):
    """Classical cleaning chain with each step's tuned parameters: interpolate -> Hampel -> band-pass."""
    P = cfg.PREP_PARAMS
    return bandpass(hampel(interpolate(X), **P["hampel"]), **P["bandpass"])


# ---------------------------------------------------------------- stronger Kalman models
def _adaptive_R(X, alpha):
    sigma = blind_noise_std(X)
    return np.broadcast_to(((alpha * sigma) ** 2 + 1e-4)[:, None, :], X.shape).astype(np.float32)


def _kalman2(z, F, Q, h, R, gate=None, gap=None, x0=None, P0=None):
    """Two-state linear Kalman filter, vectorised over (N, C). Measurement z_t = x0_t + h * x1_t + v_t.

    F, Q: 2x2 transition and process covariance; R: (N,T,C) measurement variance.
    Updates are skipped where the innovation gate fails or a gap is detected. Returns both state tracks.
    """
    N, T, C = z.shape
    (f00, f01), (f10, f11) = F
    (q00, q01), (_, q11) = Q
    a0 = np.zeros((N, C), np.float32) if x0 is None else x0[0].copy()
    a1 = z[:, 0].copy() if x0 is None else x0[1].copy()
    p00, p01, p11 = [np.full((N, C), v, np.float32) for v in (P0 or (1.0, 0.0, 1.0))]
    s0 = np.empty_like(z)
    s1 = np.empty_like(z)
    for t in range(T):
        if t > 0:                                                   # predict
            a0, a1 = f00 * a0 + f01 * a1, f10 * a0 + f11 * a1
            A = f00 * p00 + f01 * p01
            B = f00 * p01 + f01 * p11
            Cc = f10 * p00 + f11 * p01
            D = f10 * p01 + f11 * p11
            p00, p01, p11 = A * f00 + B * f01 + q00, A * f10 + B * f11 + q01, Cc * f10 + D * f11 + q11
        ph0, ph1 = p00 + h * p01, p01 + h * p11                     # P H^T
        S = ph0 + h * ph1 + R[:, t]
        innov = z[:, t] - (a0 + h * a1)
        use = np.ones((N, C), bool)
        if gate is not None:
            use &= np.abs(innov) / np.sqrt(S + 1e-8) <= gate
        if gap is not None:
            use &= ~gap[:, t]
        k0, k1 = np.where(use, ph0 / S, 0.0), np.where(use, ph1 / S, 0.0)
        a0, a1 = a0 + k0 * innov, a1 + k1 * innov
        p00, p01, p11 = p00 - k0 * ph0, p01 - k0 * ph1, p11 - k1 * ph1
        s0[:, t], s1[:, t] = a0, a1
    return s0, s1


def kalman_bias(X, q_d=1e-3, rho=0.95, alpha=1.0, gate=4.0, keep_mean=True, **_):
    """Signal + bias Kalman model: s_t = rho s_{t-1} + w (zero-mean activity), d_t = d_{t-1} + u (slow drift),
    z_t = s_t + d_t + v. Returns the activity estimate s (drift removed); keep_mean restores the window mean."""
    X = X.astype(np.float32)
    q_s = 1.0 - rho ** 2                                           # unit stationary variance of s
    s, _ = _kalman2(X, ((rho, 0.0), (0.0, 1.0)), ((q_s, 0.0), (0.0, q_d)), 1.0, _adaptive_R(X, alpha), gate,
                    gap_mask(X), P0=(1.0, 0.0, 1.0))
    if keep_mean:
        s = s - s.mean(axis=1, keepdims=True) + X.mean(axis=1, keepdims=True)
    return s.astype(np.float32)


def kalman_cv(X, q=0.1, alpha=1.0, gate=4.0, **_):
    """Constant-velocity Kalman model per channel: state (level, slope), discrete white-acceleration noise."""
    X = X.astype(np.float32)
    x0 = (X[:, 0].copy(), np.zeros_like(X[:, 0]))
    lvl, _ = _kalman2(X, ((1.0, 1.0), (0.0, 1.0)), ((q / 3, q / 2), (q / 2, q)), 0.0, _adaptive_R(X, alpha), gate,
                      gap_mask(X), x0=x0, P0=(1.0, 0.0, 1.0))
    return lvl.astype(np.float32)


def _kalman_rw(z, R, Q, gate, gap):
    """Random-walk filter that also returns filtered and predicted variances (for smoothing)."""
    N, T, C = z.shape
    x = np.empty_like(z)
    Pf = np.empty_like(z)
    Pp = np.empty_like(z)
    xp, P = z[:, 0].copy(), R[:, 0].copy()
    for t in range(T):
        Ppred = P + Q if t > 0 else P
        S = Ppred + R[:, t]
        innov = z[:, t] - xp
        use = np.abs(innov) / np.sqrt(S + 1e-8) <= gate
        use &= ~gap[:, t]
        K = np.where(use, Ppred / S, 0.0)
        xp = xp + K * innov
        P = (1.0 - K) * Ppred
        x[:, t], Pf[:, t], Pp[:, t] = xp, P, Ppred
    return x, Pf, Pp


def kalman_gap(X, q=0.2, alpha=1.0, gate=4.0, **_):
    """Adaptive random-walk Kalman that predicts through detected gaps instead of reading the zeros."""
    X = X.astype(np.float32)
    return _kalman_rw(X, _adaptive_R(X, alpha), q, gate, gap_mask(X))[0].astype(np.float32)


def kalman_rts(X, q=0.2, alpha=1.0, gate=4.0, **_):
    """kalman_gap followed by a Rauch-Tung-Striebel backward pass (offline, like the zero-phase filters)."""
    X = X.astype(np.float32)
    x, Pf, Pp = _kalman_rw(X, _adaptive_R(X, alpha), q, gate, gap_mask(X))
    xs = x.copy()
    for t in range(X.shape[1] - 2, -1, -1):
        G = Pf[:, t] / (Pp[:, t + 1] + 1e-8)
        xs[:, t] = x[:, t] + G * (xs[:, t + 1] - x[:, t + 1])
    return xs.astype(np.float32)


_FUNCS = {"none": none, "butterworth": butterworth, "kalman_fixed": kalman_fixed,
          "kalman_adaptive": kalman_adaptive, "wavelet": wavelet,
          "highpass": highpass, "bandpass": bandpass, "detrend": detrend, "baseline": baseline,
          "hampel": hampel, "interpolate": interpolate, "dsp_chain": dsp_chain,
          "kalman_bias": kalman_bias, "kalman_cv": kalman_cv, "kalman_gap": kalman_gap, "kalman_rts": kalman_rts}


def apply(name, X, params=None):
    p = dict(cfg.PREP_PARAMS.get(name, {}))
    p.update(params or {})
    return _FUNCS[name](X, **p)
