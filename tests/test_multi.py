"""Tests for the multi-dataset loaders, small networks and temporal stages."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kalmanhar import config as cfg, datasets as DS, small_models as sm, stream, temporal as T  # noqa: E402
from scripts import download_data  # noqa: E402


def _has(name):
    return download_data.ready(name, DS.data_dir())


def test_window_runs_overlap_and_purity():
    rng = np.random.default_rng(0)
    runs = [dict(subject=1, label=0, X=rng.normal(size=(300, 3)).astype(np.float32)),
            dict(subject=1, label=1, X=rng.normal(size=(200, 3)).astype(np.float32)),
            dict(subject=2, label=0, X=rng.normal(size=(50, 3)).astype(np.float32))]      # too short: dropped
    X, y, s = DS.window_runs(runs, 64)
    assert X.shape[1:] == (64, 3) and set(s) == {1}
    assert (np.diff(y) != 0).sum() == 1                                  # label-pure runs, one change
    r = stream.find_runs(X, s)
    assert r.max() + 1 == 2                                              # two recordings reconstructed from samples only
    i = np.flatnonzero(r == 0)
    assert np.array_equal(X[i[0], 32:], X[i[1], :32])


@pytest.mark.parametrize("name", ["uci_har", "motionsense", "wisdm", "pamap2"])
def test_dataset_loader_contract(name):
    if not _has(name):
        pytest.skip(f"{name} not downloaded")
    X, y, s, test, classes = DS.load_raw(name)
    spec = DS.SPEC[name]
    assert X.shape[1:] == (spec["window"], spec["channels"]) and len(classes) == y.max() + 1
    assert np.isfinite(X).all() and len(np.unique(s)) >= 9
    assert set(test) <= set(np.unique(s)) and 0 < len(test) < len(np.unique(s))
    # the stream view must work on every dataset
    r = stream.find_runs(X[:2000], s[:2000])
    assert r.max() >= 0


@pytest.mark.parametrize("name", ["motionsense", "wisdm", "pamap2"])
def test_subjects_disjoint_after_split(name):
    if not _has(name):
        pytest.skip(f"{name} not downloaded")
    from kalmanhar import data
    d, names, meta = data.prepare_dataset(None, 0, name)
    tr, va, te = (set(np.unique(d[k][2])) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te) and len(tr) >= 2


def test_model_param_budgets_and_tap_points():
    parameter_ranges = {
        "cnn": (15_000, 50_000),
        "cnn_lstm": (15_000, 50_000),
        "transformer": (15_000, 50_000),
        "resnet": (3_800_000, 3_900_000),
        "inception": (480_000, 500_000),
        "deepconvlstm": (350_000, 860_000),
    }
    for channels, window in ((9, 128), (3, 64), (18, 128)):
        for name in sm.SMALL:
            m = sm.build_small(name, channels, 6)
            n = sm.count_params(m)
            low, high = parameter_ranges[name]
            assert low <= n <= high, (name, channels, n, low, high)
            x = torch.randn(3, channels, window)
            z = m.trunk(x)
            assert z.shape[1] == m.feat_dim and m.pool(z).shape == (3, m.feat_dim, 1)
            assert m(x).shape == (3, 6) and sm.count_macs(m, channels, window) > 0


def test_kalman_layers_work_on_every_backbone():
    from kalmanhar import kalman_layers as kf
    for bb in sm.SMALL:
        assert kf.KFCNN(9, 6, "pre", "adaptive", backbone=bb)(torch.randn(2, 9, 128)).shape == (2, 6)
        assert kf.KFCNN(9, 6, "post", "adaptive", backbone=bb).forward_seq(torch.randn(2, 5, 9, 128)).shape == (2, 5, 6)


def test_temporal_stages_causal_and_group_reset():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(40, 4))
    group = np.repeat([0, 1], 20)
    hmm = T.estimate_hmm(rng.integers(0, 4, 200), np.repeat(np.arange(10), 20), 4)
    for kind, p in (("ema", 0.8), ("ma", 3), ("hmm", 1.0), ("kalman_logit", (0.2, 1.0)), ("none", None)):
        full = T.apply_stage(kind, p, Z, group, hmm)
        assert full.shape == (40, 4) and np.allclose(full.sum(1), 1, atol=1e-6)
        # causality: changing future windows must not change the past
        Z2 = Z.copy()
        Z2[30:] += 5
        assert np.allclose(full[:30], T.apply_stage(kind, p, Z2, group, hmm)[:30])
        # reset at group boundary: group 1 does not depend on group 0
        Z3 = Z.copy()
        Z3[:20] += 5
        assert np.allclose(full[20:], T.apply_stage(kind, p, Z3, group, hmm)[20:])


def test_kalman_logit_limits():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(30, 5))
    assert np.allclose(T.kalman_logit(Z, 1e6, 1.0, adaptive=False), Z, atol=1e-3)      # huge Q: follow the measurement
    smooth = T.kalman_logit(Z, 1e-9, 1.0, adaptive=False)                               # tiny Q: running mean
    assert smooth[-1].std() < Z[-1].std() + 1e-9 and np.allclose(smooth[-1], Z.mean(0), atol=1e-3)


def test_hmm_prefers_sticky_transitions():
    y = np.repeat([0, 1, 0, 1], 25)
    A, prior = T.estimate_hmm(y, np.zeros(len(y), int), 2)
    assert A[0, 0] > 0.9 and A[1, 1] > 0.9 and abs(prior.sum() - 1) < 1e-9
    P = np.tile([0.4, 0.6], (10, 1))
    P[5] = [0.6, 0.4]                                           # one flickering window inside a run of class 1
    assert T.hmm_forward(P, A, prior)[5].argmax() == 1


def test_butterworth_cutoff_clipped_below_nyquist():
    from kalmanhar import preprocess as pp
    cfg.set_dataset("wisdm")
    try:
        out = pp.butterworth(np.random.default_rng(0).normal(size=(4, 64, 3)).astype(np.float32), cutoff=12.0)
        assert np.isfinite(out).all()                           # 12 Hz > Nyquist (10 Hz) at 20 Hz sampling: clipped, not an error
    finally:
        cfg.set_dataset("uci_har")
