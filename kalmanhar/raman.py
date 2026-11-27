"""MLROD raw Raman spectra (Berlanga, Williams & Temiquel 2022): loading, severity measures and filters.

Everything here follows docs/predictions_raman.md (frozen, tag `predictions-frozen`):
  * one common wavenumber grid: the overlap of all files, 1024 points;
  * test spectra whose label is not a training class (15 = "Unknown") are excluded and counted;
  * severity indices (background, SNR, cosmic rays) with the fixed definitions of Sec. 2;
  * filters of the field (despiking, Savitzky-Golay, ALS baseline) plus the standard chain.

No fault is ever added to test data. Data are read from CSV once and cached as one .npz file.
"""
import csv
import glob
import os
import re

import numpy as np
from scipy import sparse
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from scipy.linalg import solveh_banded

CLASSES = {0: "quartz", 1: "albite", 2: "hornblende", 3: "biotite", 4: "muscovite", 5: "forsterite",
           6: "augite", 7: "enstatite", 8: "anorthite", 9: "microcline", 10: "calcite", 11: "gypsum",
           12: "quartz+albite", 13: "forsterite+augite", 14: "forsterite+albite"}
UNKNOWN = 15
N_GRID = 1024


# ---------------------------------------------------------------- reading
def _wavenumbers(header):
    """Header cells are wavenumbers; pandas-style duplicates carry a suffix ('1630.89.1')."""
    return np.array([float(re.match(r"^\s*(-?\d+(?:\.\d+)?)", h).group(1)) for h in header])


def read_file(path):
    """-> (wavenumbers sorted ascending, spectra (n, points) float64, labels (n,))."""
    import pandas as pd
    with open(path, newline="") as fh:
        head = next(csv.reader(fh))
    wn = _wavenumbers(head[1:-1])
    # column 0 is a row index (sometimes a text id): never data
    df = pd.read_csv(path, header=None, skiprows=1, usecols=range(1, len(head)), dtype=np.float64)
    X = df.iloc[:, :-1].to_numpy()
    y = df.iloc[:, -1].to_numpy().astype(int)
    wn, idx = np.unique(wn, return_index=True)          # drop duplicated columns, sort ascending
    return wn, X[:, idx], y


def parse_name(fname):
    """'L_raw_granite50dust_test_015s_10000.csv' -> dict(split, slab, dust, exposure token, file)."""
    base = os.path.basename(fname)
    exp = re.search(r"_(\d+)s[_-]", base)
    info = {"file": base, "exposure": exp.group(1) + "s" if exp else "?"}
    m = re.match(r"L_raw_(granite|gabbro)(\d+)dust_test", base)
    if m:
        info.update(split="test", slab=m.group(1), dust=int(m.group(2)))
    else:
        info.update(split="train", slab="", dust=0)
    return info


def build_cache(root, out_path):
    """Read every CSV in `root`, interpolate onto the common grid, save one .npz."""
    files = sorted(glob.glob(os.path.join(root, "*.csv")))
    if len(files) != 41:
        raise SystemExit(f"expected 41 MLROD files in {root}, found {len(files)}")
    parsed = [(parse_name(f), *read_file(f)) for f in files]
    lo = max(wn.min() for _, wn, _, _ in parsed)
    hi = min(wn.max() for _, wn, _, _ in parsed)
    grid = np.linspace(lo, hi, N_GRID)
    parts = {"X": [], "y": [], "file_id": [], "row": []}
    meta = []
    for k, (info, wn, X, y) in enumerate(parsed):
        Xi = np.stack([np.interp(grid, wn, x) for x in X]).astype(np.float32)
        parts["X"].append(Xi)
        parts["y"].append(y.astype(np.int16))
        parts["file_id"].append(np.full(len(y), k, np.int16))
        parts["row"].append(np.arange(len(y), dtype=np.int32))
        meta.append(info)
        print(f"  {info['file']:45s} {len(y):6d} spectra", flush=True)
    np.savez_compressed(out_path, grid=grid.astype(np.float32),
                        **{k: np.concatenate(v) for k, v in parts.items()},
                        files=np.array([m["file"] for m in meta]),
                        split=np.array([m["split"] for m in meta]),
                        slab=np.array([m["slab"] for m in meta]),
                        dust=np.array([m["dust"] for m in meta], np.int16),
                        exposure=np.array([m["exposure"] for m in meta]))
    print(f"wrote {out_path}: grid {lo:.2f}-{hi:.2f} cm-1, {N_GRID} points")


def minmax(X):
    lo, hi = X.min(1, keepdims=True), X.max(1, keepdims=True)
    return ((X - lo) / (hi - lo + 1e-9)).astype(np.float32)


def load(cache, seed, val_frac=0.1, keep_unknown=False):
    """-> dict with train / val / test_clean / test_dusty, each (X raw counts, y, info dict of arrays).

    Validation: one contiguous block of `val_frac` of every training file (neighbouring spots of a map are
    correlated, so a random split would leak); the block position depends on the seed.
    Test: spectra labelled Unknown (15) or with a class absent from training are excluded and counted;
    with keep_unknown, the excluded dusty spectra are returned as 'test_dusty_unknown' (never scored).
    """
    d = np.load(cache, allow_pickle=False)
    X, y, fid, row = d["X"], d["y"].astype(int), d["file_id"].astype(int), d["row"]
    split, slab, dust = d["split"][fid], d["slab"][fid], d["dust"][fid]
    rng = np.random.default_rng([7000, int(seed)])
    is_tr = split == "train"
    val = np.zeros(len(y), bool)
    for f in np.unique(fid[is_tr]):
        idx = np.flatnonzero(fid == f)
        n = max(1, int(round(val_frac * len(idx))))
        start = int(rng.integers(0, len(idx) - n + 1))
        val[idx[start:start + n]] = True
    train_classes = np.unique(y[is_tr])
    out, excluded = {}, {}
    for name, mask in (("train", is_tr & ~val), ("val", is_tr & val),
                       ("test_clean", (split == "test") & (dust == 0)),
                       ("test_dusty", (split == "test") & (dust > 0))):
        if name.startswith("test"):
            keep = np.isin(y, train_classes)
            excluded[name] = int((mask & ~keep).sum())
            if keep_unknown and name == "test_dusty":
                m_u = mask & ~keep
                out["test_dusty_unknown"] = (X[m_u], y[m_u], {"slab": slab[m_u]})
            mask = mask & keep
        out[name] = (X[mask], y[mask], {"slab": slab[mask], "file_id": fid[mask], "row": row[mask]})
    out["grid"], out["excluded"], out["classes"] = d["grid"], excluded, train_classes
    return out


# ---------------------------------------------------------------- severity (frozen definitions)
_BANDS = {}


def _penalty_bands(L, lam):
    """Upper banded form (3 x L) of lam * D D^T, D the second-difference matrix (pentadiagonal)."""
    key = (L, lam)
    if key not in _BANDS:
        D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2), dtype=float)
        DD = (lam * (D @ D.T)).todia()
        ab = np.zeros((3, L))
        for off in (0, 1, 2):
            diag = DD.diagonal(off)
            ab[2 - off, off:] = diag
        _BANDS[key] = ab
    return _BANDS[key]


def als_baseline(x, lam=1e5, p=0.01, n_iter=10):
    """Asymmetric least squares baseline (Eilers & Boelens 2005) for one spectrum (banded solver)."""
    L = len(x)
    pen = _penalty_bands(L, lam)
    w = np.ones(L)
    for _ in range(n_iter):
        ab = pen.copy()
        ab[2] += w
        z = solveh_banded(ab, w * x)
        w = p * (x > z) + (1 - p) * (x < z)
    return z


def background_index(X):
    """Mean ALS baseline / spectrum range, after subtracting the spectrum minimum."""
    out = np.empty(len(X))
    for i, x in enumerate(X):
        x = x - x.min()
        out[i] = als_baseline(x).mean() / (x.max() + 1e-9)
    return out


def snr(X):
    """(max - min of the Savitzky-Golay smoothed spectrum, window 11, order 3) / sd of the residual."""
    S = savgol_filter(X, 11, 3, axis=1)
    return (S.max(1) - S.min(1)) / ((X - S).std(1) + 1e-9)


def cosmic_ray_mask(X, k=10.0, size=7):
    """Cosmic-ray pixels (frozen definition): more than k robust sd above a 7-point running median, in an
    event of width 1-2 pixels whose outer neighbours are both below half the event's smaller excess.
    Raman bands are wider than this, so they are not flagged."""
    r = X - median_filter(X, size=(1, size), mode="mirror")
    sd = 1.4826 * np.median(np.abs(r), axis=1, keepdims=True) + 1e-9
    cand = r > k * sd
    pad = np.pad(r, ((0, 0), (2, 2)), mode="edge")
    l2, l1, r1, r2 = pad[:, :-4], pad[:, 1:-3], pad[:, 3:-1], pad[:, 4:]
    single = cand & (l1 < 0.5 * r) & (r1 < 0.5 * r)
    # 2-pixel event: this pixel and its right partner are candidates, and the pixels outside the pair
    # (left of this one, right of the partner) are below half the smaller of the two excesses
    partner = np.zeros_like(cand)
    partner[:, :-1] = cand[:, 1:]
    m = np.minimum(r, r1)
    pair_left = cand & partner & (l1 < 0.5 * m) & (r2 < 0.5 * m)
    pair = pair_left.copy()
    pair[:, 1:] |= pair_left[:, :-1]                    # mark the partner pixel too
    return single | pair


def cosmic_ray_count(X):
    return cosmic_ray_mask(X).sum(1)


def severity(X):
    return {"background": background_index(X), "snr": snr(X), "cosmic": cosmic_ray_count(X)}


# ---------------------------------------------------------------- filters (applied to raw counts)
def despike(X, k=10.0, size=7):
    """Replace detected cosmic-ray pixels by the running median."""
    m = cosmic_ray_mask(X, k, size)
    med = median_filter(X, size=(1, size), mode="mirror")
    return np.where(m, med, X).astype(np.float32)


def savgol(X, window=11, order=3):
    return savgol_filter(X, int(window), int(order), axis=1).astype(np.float32)


def als(X, lam=1e5, p=0.01):
    """Subtract the ALS baseline from every spectrum."""
    return np.stack([x - als_baseline(x, lam, p) for x in X.astype(np.float64)]).astype(np.float32)


def standard_chain(X, k=10.0, window=11, order=3, lam=1e5, p=0.01):
    """The field's usual order: despike, then Savitzky-Golay, then ALS."""
    return als(savgol(despike(X, k), window, order), lam, p)
