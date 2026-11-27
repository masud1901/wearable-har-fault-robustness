# Pre-registered predictions: from wearable sensors to raw Raman spectra of Mars-analogue minerals

**Status: FROZEN (v2), 2026-11-27.** Written before any model has been trained on the Raman data. Only the
file formats and a few raw spectra were inspected (to confirm that the data are raw). Approved by the author and
frozen in the git commit tagged `predictions-frozen`; it is never edited after that, and every
prediction is reported as supported, not supported, or not testable, with the numbers.

v1 of this file proposed simulated faults on preprocessed bacteria spectra. It was dropped: the theory is
tested here only on faults that occurred physically during measurement.

## 1. Source of the predictions (wearable study, `results_kaggle/v2`)

| | Finding (1D-CNN, severe level, 3 datasets) |
|---|---|
| F1 | Augmentation that never saw a slow additive fault (drift) gives no protection against it (-1.2 to +1.1 pts vs an undefended model). |
| F2 | Against broadband noise it transfers partly (+6.4 to +11.4 pts vs undefended, 21-29 pts below augmentation that saw noise). |
| F3 | Sparse impulsive faults (spikes) are covered by augmentation trained on other faults. |
| F4 | A filter whose model matches the fault covers it without training examples; baseline removal beats held-out augmentation under unseen drift on all 3 datasets. |
| F5 | Match beats sophistication: median baseline removal repairs drift (+16.5 to +25.6 pts) where every Kalman model fails (at most +8.3). |
| F6 | A filter that removes informative low-frequency content costs clean accuracy (highpass: -4.4 to -9.0 pts). |
| F7 | Accuracy tracks representation stability (Spearman rho 0.64-0.74), least for sparse faults. |
| F8 | Augmentation that saw the fault is the strongest single defence on it. |

## 2. Data and the real faults

MLROD (Berlanga, Williams & Temiquel 2022, Earth and Space Science; Open Data Repository, CC BY-NC).
Raw counts, no cosmic ray removal, no baseline correction. 41 files, checksums in `data/mlrod/SHA256SUMS`.

- **Training:** about 88,700 spectra of 12 minerals and 3 binary mixtures (15 classes), exposures 0.03-120 s.
- **Clean test:** about 20,000 spectra of a granite and a gabbro slab, 0% dust.
- **Dusty test:** about 19,700 spectra of the same slabs under about 50% basaltic dust cover.

All spectra are interpolated onto one grid (the common range of all files, at most 141-1100 cm-1,
1024 points). Test spectra whose label is not one of the training classes are excluded and counted.

**Real faults, none simulated in any test data:**
- **Dust** (the held-out fault): never present in training; raises the background and lowers peak contrast.
- **Background** (fluorescence, detector offset): varies naturally between spectra.
- **Noise:** set by exposure time and signal strength.
- **Cosmic rays:** present throughout, more frequent at long exposures.

**Severity is measured, never injected.** For every test spectrum, with these fixed definitions:
- *Background index* B: mean of an asymmetric least squares (ALS) baseline (lambda = 1e5, p = 0.01),
  divided by the spectrum's range (max - min), after subtracting the spectrum's minimum.
- *SNR*: (max - min of the Savitzky-Golay smoothed spectrum, window 11, order 3) divided by the standard
  deviation of the residual (spectrum minus smoothed spectrum).
- *Cosmic-ray count* K: pixels more than 10 robust standard deviations above a 7-point running median whose
  two neighbours are both below half its excess (width of 1-2 pixels, narrower than Raman bands).

Strata are quintiles of each index over the pooled clean and dusty test sets.

## 3. Defences compared

- **Undefended:** model trained on raw spectra (each spectrum min-max scaled).
- **Filters** (applied to training and test spectra alike), tuned on validation spectra held out from the
  training files, never on test data:
  - despiking (median-based);
  - Savitzky-Golay smoothing;
  - ALS baseline removal;
  - our Kalman models (fixed, adaptive, RTS smoother);
  - the field's standard chain: despike, then Savitzky-Golay, then ALS.
- **Augmentation** (synthetic at training time only; this is the defence being tested), four families:
  - noise;
  - smooth background;
  - spikes;
  - gain and contrast change.

  *Full augmentation* uses all four; *augmentation without background* uses the other three.
- **Models:** our 1D-CNN, plus the published Raman classifiers re-implemented by Sineesh & Kamsali
  (arXiv:2601.16107): Deep CNN, SANet, RamanNet, Transformer and RamanFormer. License to be confirmed
  before use.

Three seeds per configuration. Intervals are 95% bootstrap intervals over test spectra (stated limitation:
neighbouring spots on a slab are correlated). Significance uses Benjamini-Hochberg correction at a false
discovery rate of 5% within each prediction.

The *dust drop* of a model is Delta = accuracy(0% dust) - accuracy(50% dust), on the same slabs.

## 4. Precondition

- **R0.** For the undefended 1D-CNN, Delta is at least 5 pts. If not, dust is too mild a fault, and R1-R4
  are reported as not testable.

## 5. Predictions

- **R1 (F1, unseen slow fault).** Augmentation without background keeps most of the dust drop:
  Delta(aug. without background) >= 0.7 x Delta(undefended).
- **R2 (F8).** Full augmentation, whose background family resembles dust, roughly halves it:
  Delta(full aug.) <= 0.5 x Delta(undefended).
- **R3 (F4, matched filter).** The undefended model behind ALS baseline removal:
  - halves the dust drop: Delta(ALS) <= 0.5 x Delta(undefended);
  - and is more accurate on dusty spectra than augmentation without background (significant).
- **R4 (F5, match over sophistication).** On dusty spectra, ALS beats every Kalman model (fixed, adaptive,
  RTS) by at least 3 pts. Kalman smoothers track the background instead of removing it.
- **R5 (F3, a fault already present in training).** Real cosmic rays are present in the raw training data,
  so for every defence, accuracy differs by less than 3 pts between the lowest and highest
  cosmic-ray-count quintile of the clean test set.
- **R6 (F2, noise).** On the clean test set:
  - the undefended model's accuracy falls from the highest to the lowest SNR quintile;
  - Savitzky-Golay or RTS smoothing reduces that fall by at least 30%.
- **R7 (F6).** ALS baseline removal costs at most 2 pts of clean accuracy. Broad backgrounds carry little
  mineral information, unlike gravity in the wearable data.
- **R8 (F7, mechanism).** Representation stability is measured without paired clean copies: the cosine
  similarity between a test spectrum's embedding and the mean training embedding of its true class.
  Across models, dust levels and severity quintiles, Spearman rho between mean similarity and accuracy is
  at least 0.5.
- **R9 (failure point).** On the dusty test set, sorted by background index B:
  - the failure point is the first quintile where accuracy falls more than 10 pts below that model's
    clean-test accuracy;
  - it comes later for ALS and full augmentation than for the undefended model and for augmentation
    without background.
- **R10 (field methods).** The direction of R1-R3 (which defence reduces the dust drop and which does not)
  holds for at least 4 of the 5 published Raman models.
- **R11 (combination).** Augmentation without background, trained and tested behind ALS baseline
  removal, has a dust drop no larger than the better of its two parts:
  Delta(aug. without background + ALS) <= min(Delta(ALS), Delta(aug. without background)) + 1 pt.
  Written from the theory alone, before the wearable combination run finished. Neither that run nor any
  Raman result informed it.

## 6. What would count against the theory

- R1 failing means augmentation transferred to a real unseen fault. That contradicts F1.
- R3 failing means the physically matched filter did not cover it. That contradicts F4.

Either outcome is reported prominently, not explained away.

## 7. Known limitations

- Dust is one real held-out fault; there is no second independent one yet. A candidate is the RRUFF
  external test set (different instrument and lasers).
- Test spectra come from two slabs only, so between-sample variance is limited.
- Augmentation is synthetic by design. Only the test faults are required to be real.
