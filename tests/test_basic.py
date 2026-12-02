import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kalmanhar import config as cfg, data, features, models, preprocess as pp  # noqa: E402

rng = np.random.default_rng(0)
T = 128


def _sig(n=20, c=9):
    t = np.linspace(0, 4 * np.pi, T)
    return (np.sin(t)[None, :, None] + 0.0 * rng.normal(size=(n, T, c))).astype(np.float32)


def test_shapes_all_preps():
    X = _sig()
    for name in cfg.PREPS:
        out = pp.apply(name, X)
        assert out.shape == X.shape and out.dtype == np.float32 and np.isfinite(out).all(), name


def test_none_is_identity():
    X = _sig()
    assert np.array_equal(pp.apply("none", X), X)


def test_filters_reduce_noise():
    clean = _sig(50)
    noisy = clean + 0.5 * rng.normal(size=clean.shape).astype(np.float32)
    base = data.snr_db(clean, noisy)
    for name in ("butterworth", "kalman_fixed", "kalman_adaptive", "wavelet"):
        assert data.snr_db(clean, pp.apply(name, noisy)) > base, name


def test_kalman_limits():
    X = _sig(5) + 0.3 * rng.normal(size=(5, T, 9)).astype(np.float32)
    tiny_r = pp.kalman_fixed(X, q=1.0, r=1e-8)
    assert np.allclose(tiny_r, X, atol=1e-3)           # trusts the measurement
    huge_r = pp.kalman_fixed(X, q=1e-8, r=1e8)
    # R huge => measurements barely trusted; with P0=R the filter becomes a running
    # mean, so the late-window output varies far less than the raw measurement.
    assert huge_r[:, 64:].std(1).mean() < 0.3 * X[:, 64:].std(1).mean()


def test_blind_noise_std_recovers_sigma():
    X = (0.4 * rng.normal(size=(200, T, 3))).astype(np.float32)
    assert abs(pp.blind_noise_std(X).mean() - 0.4) < 0.03


def test_features_finite_and_fixed_size():
    X = rng.normal(size=(30, T, 9)).astype(np.float32)
    f = features.extract(X)
    assert f.shape[0] == 30 and np.isfinite(f).all()
    assert features.extract(X[:5]).shape[1] == f.shape[1]
    const = np.ones((4, T, 9), np.float32)
    assert np.isfinite(features.extract(const)).all()


def test_models_forward_shapes():
    import torch
    x = torch.randn(4, 9, T)
    for name in ("cnn", "cnn_lstm"):
        assert models.build_torch(name, 9, 6)(x).shape == (4, 6)
    assert models.CNN1D(9, 6).trunk(x).shape == (4, 128, T // 4)


def test_corruption_deterministic_and_paired():
    X = _sig(30)
    a = data.corrupt(X, "awgn", 5.0, seed=1, cond_index=3)
    b = data.corrupt(X, "awgn", 5.0, seed=1, cond_index=3)
    c = data.corrupt(X, "awgn", 5.0, seed=2, cond_index=3)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.array_equal(data.corrupt(X, "clean", 0, 0), X)
    d = data.corrupt(X, "dropout", 0.3, seed=0, cond_index=1)
    assert (d == 0).mean() > 0.2                       # samples zeroed, no mask returned


def test_split_disjoint_and_train_normalised():
    d, names, meta = data.load(0)
    tr, va, te = (set(np.unique(d[k][2])) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(te) == 9 and len(names) == 6
    flat = d["train"][0].reshape(-1, 9)
    assert np.allclose(flat.mean(0), 0, atol=1e-3) and np.allclose(flat.std(0), 1, atol=1e-2)


def test_kalman_time_limits_and_shapes():
    import torch
    from kalmanhar import kalman_layers as kf
    z = torch.randn(3, 8, 20)
    Q = torch.full((1, 8, 1), 1e6)
    assert torch.allclose(kf.kalman_time(z, Q, 1.0), z, atol=1e-3)      # huge Q: trust measurement
    Q = torch.full((1, 8, 1), 1e-9)
    out = kf.kalman_time(z, Q, 1.0)                                     # tiny Q: running mean
    assert out.shape == z.shape and out[:, :, -1].std() < z[:, :, -1].std()
    h = torch.randn(2, 10, 8)
    assert kf.kalman_seq(h, torch.tensor(1e6), torch.ones(2, 10, 8)).shape == h.shape


def test_kfcnn_variants_forward_and_grad():
    import torch
    from kalmanhar import kalman_layers as kf
    x = torch.randn(4, 9, T)
    for place in ("none", "pre"):
        for mode in ("fixed", "adaptive"):
            m = kf.KFCNN(9, 6, place, mode)
            m.train()
            out = m(x)
            assert out.shape == (4, 6)
            out.sum().backward()
            assert m.log_q.grad is not None or place == "none"
    m = kf.KFCNN(9, 6, "post", "adaptive")
    assert m.forward_seq(torch.randn(2, 7, 9, T)).shape == (2, 7, 6)


def test_stream_overlap_shared_and_label_free():
    from kalmanhar import stream
    d, _, _ = data.load(0)
    X, y, s = d["test"]
    r = stream.find_runs(X, s)
    c = stream.corrupt_stream_cond(X, r, "awgn", 5.0, 0, 1)
    idx = np.flatnonzero(r == r[0])
    assert len(idx) > 2 and np.allclose(c[idx[0], 64:], c[idx[1], :64])
    assert np.array_equal(stream.corrupt_stream_cond(X, r, "clean", 0, 0, 0), X)
    assert not np.allclose(c, X)


def test_noiseaware_augment_corrupts_some_runs_keeps_overlap():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from experiments.run_noiseaware import make_augment
    from kalmanhar import stream
    d, _, _ = data.load(0)
    X, y, s = d["train"]
    r = stream.find_runs(X, s)
    aug = make_augment(X, r, p_clean=0.2)
    out = aug(np.random.default_rng(0))
    assert out.shape == X.shape and out.dtype == np.float32 and np.isfinite(out).all()
    changed = np.array([not np.allclose(out[r == k], X[r == k]) for k in np.unique(r)])
    assert 0.5 < changed.mean() < 0.95                         # ~80% of runs corrupted, ~20% clean
    idx = np.flatnonzero(r == np.unique(r)[np.argmax(changed)])
    assert len(idx) > 2 and np.allclose(out[idx[0], 64:], out[idx[1], :64])   # overlap shares corruption


def test_download_script_detects_local_dataset():
    from scripts import download_data
    assert download_data.is_ready(cfg.UCI_ROOT)
    assert not download_data.is_ready("/nonexistent")


def test_load_official_split_sizes():
    full, names = data.load_official_split()
    assert len(full["train"][0]) == 7352 and len(full["test"][0]) == 2947
    assert len(np.unique(full["train"][2])) == 21 and len(np.unique(full["test"][2])) == 9


def test_drift_filters_remove_slow_offset():
    clean = _sig(30)
    drift = clean + 1.5 * np.linspace(-1, 1, T)[None, :, None].astype(np.float32)
    err = lambda x: float(np.mean((x - x.mean(1, keepdims=True) - (clean - clean.mean(1, keepdims=True))) ** 2))
    base = err(drift)
    for name in ("detrend", "highpass", "kalman_bias"):
        assert err(pp.apply(name, drift)) < base, name


def test_gap_handling():
    clean = _sig(10) + 2.0                       # strictly non-zero signal
    holed = clean.copy()
    holed[:, 40:60] = 0.0
    for name in ("interpolate", "kalman_gap", "kalman_rts"):
        out = pp.apply(name, holed)
        assert np.abs(out[:, 40:60] - clean[:, 40:60]).mean() < np.abs(holed[:, 40:60] - clean[:, 40:60]).mean(), name


def test_hampel_removes_spikes():
    clean = _sig(10)
    spiky = clean.copy()
    spiky[:, ::17] += 8.0
    out = pp.apply("hampel", spiky)
    assert np.abs(out - clean).max() < np.abs(spiky - clean).max()


def test_kalman_cv_tracks_ramp():
    ramp = np.tile(np.linspace(0, 5, T, dtype=np.float32)[None, :, None], (4, 1, 3))
    noisy = ramp + 0.2 * rng.normal(size=ramp.shape).astype(np.float32)
    assert np.mean((pp.kalman_cv(noisy, q=0.01) - ramp)[:, 20:] ** 2) < np.mean((noisy - ramp)[:, 20:] ** 2)


def test_kalman_rts_smooths_beyond_forward_filter():
    clean = _sig(4, 3)
    noisy = clean + 0.3 * rng.normal(size=clean.shape).astype(np.float32)
    fwd, rts = pp.kalman_gap(noisy), pp.kalman_rts(noisy)
    assert not np.allclose(fwd, rts)
    assert np.mean((rts - clean) ** 2) < np.mean((fwd - clean) ** 2)


def test_resnet1d_standard_backbone():
    import torch
    from kalmanhar import small_models as SM
    for channels, window in ((9, 128), (3, 64), (18, 128)):
        m = SM.build_small("resnet", channels, 6)
        x = torch.randn(4, channels, window)
        emb = m.pool(m.trunk(x)).squeeze(-1)
        assert emb.shape == (4, 512) and m.feat_dim == 512
        assert m(x).shape == (4, 6)
    n = SM.count_params(SM.build_small("resnet", 9, 6))
    assert 3.0e6 < n < 4.5e6, n


def test_inception_and_deepconvlstm_backbones():
    import torch
    from kalmanhar import small_models as SM
    for name in ("inception", "deepconvlstm"):
        for channels, window in ((9, 128), (3, 64), (18, 128)):
            m = SM.build_small(name, channels, 6).eval()
            x = torch.randn(4, channels, window)
            assert m.pool(m.trunk(x)).shape == (4, 128, 1) and m.feat_dim == 128
            assert m(x).shape == (4, 6)
            m.train()
            m(x).sum().backward()
            assert all(p.grad is not None for p in m.parameters())
    # parameter count of one InceptionTime network for a univariate-style sanity range
    assert 4.0e5 < SM.count_params(SM.build_small("inception", 9, 6)) < 5.5e5
    trunk = SM.build_small("deepconvlstm", 9, 6).trunk
    assert trunk(torch.randn(2, 9, 128)).shape == (2, 128, 112)          # four unpadded 5-tap convolutions
