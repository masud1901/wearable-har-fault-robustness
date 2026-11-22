"""Continuous-stream view of UCI-HAR windows.

Windows have 50% overlap and are stored in time order per subject (all datasets). Runs of consecutive overlapping windows can be stitched back into a
continuous recording (detected from raw samples only, never from labels), so a
corruption can be applied once per sample and shared by overlapping windows,
as it would be on a real sensor.
"""
import numpy as np



def find_runs(X, subject):
    """Return run_id (N,) : windows i,i+1 are in the same run iff they are the same
    subject and the second half of i equals the first half of i+1."""
    HALF = X.shape[1] // 2
    same = np.array([subject[i] == subject[i + 1] and np.array_equal(X[i, HALF:], X[i + 1, :HALF])
                     for i in range(len(X) - 1)], dtype=bool)
    run_id = np.concatenate(([0], np.cumsum(~same)))
    return run_id


def _stream(X, idx):
    HALF = X.shape[1] // 2
    return np.concatenate([X[idx, :HALF].reshape(-1, X.shape[-1]), X[idx[-1], HALF:]], axis=0)


def corrupt_stream(X, run_id, kind, severity, rng):
    """Corrupt each stitched run once, then re-window. Same severity semantics as
    scripts/robust_pipeline.corrupt (noise in normalised units, drift amplitude,
    spike rate/magnitude, dropout burst = fraction of a 128-sample window per
    channel per 128-sample block). No mask is returned."""
    if kind == "clean":
        return X.copy()
    out = X.copy()
    T = X.shape[1]
    HALF = T // 2
    for r in np.unique(run_id):
        idx = np.flatnonzero(run_id == r)
        S = _stream(X, idx).astype(np.float32)
        L, C = S.shape
        if kind == "awgn":
            S = S + rng.normal(size=S.shape).astype(np.float32) * 10 ** (-severity / 20)
        elif kind == "drift":
            f = rng.uniform(0.2, 1.2, (1, C))
            ph = rng.uniform(0, 2 * np.pi, (1, C))
            n = np.arange(L, dtype=np.float32)[:, None]
            S = S + (severity * np.sin(2 * np.pi * f * n / T + ph)).astype(np.float32)
        elif kind == "spikes":
            rate, mag = severity
            S = S + (rng.random(S.shape) < rate) * rng.normal(size=S.shape).astype(np.float32) * mag
        elif kind == "dropout":
            blen = max(1, round(T * severity))
            for c in range(C):
                for b0 in range(0, L, T):
                    start = b0 + int(rng.integers(0, T))
                    S[start:min(start + blen, L), c] = 0.0
        else:
            raise ValueError(kind)
        for k, i in enumerate(idx):
            out[i] = S[HALF * k:HALF * k + T]
    return out.astype(np.float32)


def corrupt_stream_cond(X, run_id, kind, severity, seed, cond_index):
    """Deterministic per (seed, condition); shared by every method."""
    rng = np.random.default_rng([30000, int(seed), int(cond_index)])
    return corrupt_stream(X, run_id, kind, severity, rng)


def corrupt_stream_mixed(X, run_id, seed):
    """Mid-severity mixture (one kind per run, round-robin) for tuning on validation."""
    specs = (("awgn", 5.0), ("drift", 0.75), ("spikes", (.01, 3.0)), ("dropout", 0.15))
    rng = np.random.default_rng([40000, int(seed)])
    out = X.copy()
    for k, r in enumerate(np.unique(run_id)):
        sel = run_id == r
        kind, sev = specs[k % 4]
        out[sel] = corrupt_stream(X[sel], np.zeros(sel.sum(), int), kind, sev, rng)
    return out
