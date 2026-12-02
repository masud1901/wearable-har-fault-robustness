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
    thr = W.calibrate(ref, Ev, Lv, np.arange(len(Ev)) % 5, batch_size=200, n_boot=300)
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


def test_calibration_batches_come_from_one_subject_each():
    subj = np.repeat([3, 7, 9], [50, 200, 400])
    batches = list(W.subject_batches(subj, 100, 300, np.random.default_rng(0)))
    first = [subj[b[0]] for b in batches]
    assert all(len(np.unique(subj[b])) == 1 for b in batches)
    assert [first.count(s) for s in (3, 7, 9)] == [100, 100, 100]
    assert {len(b) for b in batches} == {50, 100}


def test_thresholds_cover_differences_between_subjects():
    """Subjects differ by their own offset: pooled batches average it away and alarm on clean new subjects."""
    ref, _, _ = _reference()
    offsets = rng.normal(0.0, 0.6, size=(40, D)).astype(np.float32)

    def subject(i, n=200):
        E, L, y = _data(n)
        return E + offsets[i], L, y

    val = [subject(i) for i in range(10)]
    Ev, Lv = np.concatenate([v[0] for v in val]), np.concatenate([v[1] for v in val])
    subj = np.repeat(np.arange(10), 200)
    per_subject = W.calibrate(ref, Ev, Lv, subj, batch_size=200)
    pooled = W.calibrate(ref, Ev, Lv, np.zeros(len(Ev)), batch_size=200)
    new = [W.score_batch(ref, *subject(i)[:2]) for i in range(10, 40)]
    for k in ("mahal", "frechet"):
        rate_per = np.mean([s[k] > per_subject[k] for s in new])
        rate_pooled = np.mean([s[k] > pooled[k] for s in new])
        assert rate_per < rate_pooled, (k, rate_per, rate_pooled)


def test_model_without_embeddings_gets_confidence_scores_only():
    _, Lv = _data(600)[:2]
    yv = Lv.argmax(1)
    yv[::10] = (yv[::10] + 1) % K
    ref = W.Reference(None, None, None, Lv, yv)
    subj = np.arange(len(Lv)) % 3
    thr = W.calibrate(ref, None, Lv, subj, batch_size=100, n_boot=60)
    s = W.score_batch(ref, None, Lv[:100])
    assert np.isfinite([s["msp"], s["atc"], thr["msp"], thr["atc"]]).all()
    assert np.isnan([s["mahal"], s["frechet"], thr["mahal"], thr["frechet"]]).all()


def test_fast_mahalanobis_matches_the_direct_formula():
    ref, Ev, _ = _reference()
    E = Ev[:200].astype(np.float64)
    d = E[:, None, :] - ref.means[None, :, :]
    direct = np.einsum("nkf,fg,nkg->nk", d, ref.precision, d, optimize=True).min(1)
    assert np.allclose(ref.mahalanobis(E), direct, rtol=1e-6, atol=1e-6)
