"""Fast checks of kalmanhar.warn on synthetic embeddings (no data, no training; run in the Kaggle preflight)."""
import numpy as np

from kalmanhar import warn as W

rng = np.random.default_rng(0)
K, D = 4, 24


def _data(n, shift=0.0, noise=1.0):
    y = rng.integers(0, K, n)
    centres = np.eye(K, D) * 6.0
    E = centres[y] + noise * rng.normal(size=(n, D)) + shift
    logits = (E[:, :K] - E[:, :K].max(1, keepdims=True)) * 0.5
    return E.astype(np.float32), logits.astype(np.float32), y


def _reference():
    Et, _, yt = _data(3000)
    Ev, Lv, yv = _data(1500)
    return W.Reference(Et, yt, Ev, Lv, yv), Ev, Lv


def test_scores_rise_with_embedding_shift():
    ref, _, _ = _reference()
    E0, L0, _ = _data(400)
    E1, L1, _ = _data(400, shift=2.5, noise=2.0)
    s0, s1 = W.score_batch(ref, E0, L0), W.score_batch(ref, E1, L1)
    assert s1["mahal"] > s0["mahal"] and s1["frechet"] > s0["frechet"]


def test_atc_reproduces_validation_accuracy():
    ref, Ev, Lv = _reference()
    s = W.score_batch(ref, Ev, Lv)
    assert abs((1.0 - s["atc"]) - ref.val_acc) < 0.02


def test_alarm_rate_on_clean_batches_is_near_five_percent():
    ref, Ev, Lv = _reference()
    thr = W.calibrate(ref, Ev, Lv, batch_size=200, n_boot=300)
    alarms = {k: [] for k in W.SCORES}
    for _ in range(300):
        E, L, _ = _data(200)
        s = W.score_batch(ref, E, L)
        for k in W.SCORES:
            alarms[k].append(s[k] > thr[k])
    for k in ("msp", "mahal", "frechet"):
        assert 0.0 <= np.mean(alarms[k]) < 0.2, (k, np.mean(alarms[k]))


def test_oracle_zero_for_identical_embeddings():
    ref, Ev, Lv = _reference()
    s = W.score_batch(ref, Ev[:100], Lv[:100], E_clean=Ev[:100])
    assert abs(s["oracle"]) < 1e-5
