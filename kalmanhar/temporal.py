"""Training-free temporal stages applied to a trained recogniser's outputs across consecutive windows.

All stages are causal (online): the output for window t uses only windows <= t of the same group
(group = one wearer's stream; the state is reset only at group boundaries, never on labels).

  ema          exponential moving average of class probabilities
  ma           moving average of class probabilities over the last w windows
  hmm          forward (filtering) recursion of a first-order HMM: transition matrix estimated from the
               training label sequence, emissions = probabilities / class prior (scaled likelihoods)
  kalman_logit random-walk Kalman filter on the logits: the network's inference is the *measurement*;
               its noise is larger when the prediction is uncertain (normalised entropy), so the gain
               decides how far the filtered state follows the current prediction
"""
import numpy as np
from scipy.signal import lfilter


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def ema(x, lam):
    """Causal EMA along axis 0, initialised at x[0]."""
    if lam == 0:
        return x
    zi = (lam * x[0])[None]
    return lfilter([1 - lam], [1, -lam], x, axis=0, zi=zi)[0]


def causal_ma(x, w):
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - w)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]


def estimate_hmm(y, subject, n_classes, smooth=1.0):
    """Transition matrix and class prior from the training label sequence (consecutive windows of a subject)."""
    A = np.full((n_classes, n_classes), smooth)
    for s in np.unique(subject):
        ys = y[subject == s]
        np.add.at(A, (ys[:-1], ys[1:]), 1.0)
    A /= A.sum(1, keepdims=True)
    prior = np.bincount(y, minlength=n_classes).astype(float) + smooth
    return A, prior / prior.sum()


def hmm_forward(P, A, prior, beta=1.0):
    """Online HMM filtering of per-window class probabilities P (N,K). beta tempers the emission."""
    lik = (P / prior[None]) ** beta
    out = np.empty_like(P)
    alpha = prior * lik[0]
    alpha /= alpha.sum()
    out[0] = alpha
    for t in range(1, len(P)):
        alpha = (alpha @ A) * lik[t]
        alpha /= alpha.sum() + 1e-12
        out[t] = alpha
    return out


def kalman_logit(Z, q, r, adaptive=True):
    """Random-walk Kalman filter on logits Z (N,K), per class.

    Q = q (per step); R_t = r * (0.25 + H_t/log K) if adaptive else r, where H_t is the entropy of
    softmax(Z_t): an uncertain prediction is a noisier measurement."""
    N, K = Z.shape
    if adaptive:
        P = softmax(Z)
        H = -(P * np.log(P + 1e-12)).sum(1) / np.log(K)
        R = r * (0.25 + H)
    else:
        R = np.full(N, float(r))
    x = Z[0].copy()
    cov = R[0]
    out = np.empty_like(Z)
    out[0] = x
    for t in range(1, N):
        pred = cov + q
        gain = pred / (pred + R[t])
        x = x + gain * (Z[t] - x)
        cov = (1 - gain) * pred
        out[t] = x
    return out


KINDS = ("ema", "ma", "hmm", "kalman_logit")
GRIDS = {
    "ema": [0.2, 0.4, 0.6, 0.8, 0.9, 0.95],
    "ma": [2, 3, 5, 8, 12],
    "hmm": [0.5, 1.0],
    "kalman_logit": [(q, r) for q in (0.05, 0.2, 1.0, 5.0) for r in (0.5, 2.0)],
}


def apply_stage(kind, param, Z, group, hmm=None):
    """Smoothed class probabilities (N,K) from logits Z (N,K), reset at group boundaries."""
    out = np.empty((len(Z), Z.shape[1]))
    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        z = Z[idx]
        if kind == "none":
            p = softmax(z)
        elif kind == "ema":
            p = ema(softmax(z), param)
        elif kind == "ma":
            p = causal_ma(softmax(z), param)
        elif kind == "hmm":
            p = hmm_forward(softmax(z), hmm[0], hmm[1], param)
        elif kind == "kalman_logit":
            p = softmax(kalman_logit(z, param[0], param[1]))
        else:
            raise ValueError(kind)
        out[idx] = p
    return out
