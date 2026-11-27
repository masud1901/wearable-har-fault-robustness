"""Fast checks of kalmanhar.raman on synthetic spectra (no MLROD data needed; run in the Kaggle preflight)."""
import numpy as np

from kalmanhar import raman as R

rng = np.random.default_rng(0)
G = np.linspace(141, 1100, 1024)


def _spectrum(background=0.0):
    peaks = 800 * np.exp(-0.5 * ((G - 465) / 4) ** 2) + 300 * np.exp(-0.5 * ((G - 205) / 6) ** 2)
    return 1000 + background * (G - 141) / 959 + peaks + rng.normal(0, 5, G.size)


def test_als_removes_smooth_background():
    x = _spectrum(background=600)
    corrected = R.als(x[None])[0]
    assert np.median(corrected) < 0.1 * np.median(x)            # offset and slope gone
    assert corrected[np.argmin(np.abs(G - 465))] > 600            # peak kept


def test_cosmic_ray_detected_but_raman_band_is_not():
    x = _spectrum()
    clean_count = R.cosmic_ray_count(x[None])[0]
    x[500] += 3000                                                # 1-pixel cosmic ray
    x[700:702] += 2500                                            # 2-pixel cosmic ray
    m = R.cosmic_ray_mask(x[None])[0]
    assert m[500] and m[700] and m[701]
    assert not m[np.argmin(np.abs(G - 465))]                      # sharp Raman band is not flagged
    assert R.cosmic_ray_count(x[None])[0] == clean_count + 3


def test_despike_restores_spectrum():
    x = _spectrum()
    y = x.copy()
    y[300] += 4000
    assert abs(R.despike(y[None])[0][300] - x[300]) < 50


def test_severity_indices_order():
    low, high = _spectrum(0)[None], _spectrum(2000)[None]
    assert R.background_index(high)[0] > R.background_index(low)[0]
    noisy = low + rng.normal(0, 60, low.shape)
    assert R.snr(noisy)[0] < R.snr(low)[0]


def test_minmax_range():
    X = R.minmax(np.stack([_spectrum(), _spectrum(500)]))
    assert np.allclose(X.min(1), 0) and np.allclose(X.max(1), 1, atol=1e-5)
