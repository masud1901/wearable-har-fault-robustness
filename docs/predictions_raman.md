# Pre-registered predictions: from wearable sensors to Raman spectroscopy

Status: DRAFT, written 2026-11-27, before any Raman experiment was run. Each prediction is derived
only from the wearable activity recognition results (UCI-HAR, MotionSense, WISDM; `results_kaggle/v2`).
The final version is committed to git before the first Raman training run, so the commit history
shows that predictions came first. Predictions are never edited after that; misses are reported.

## 1. What the controlled study found (the source of the predictions)

| Finding (wearables, 1D-CNN, severe level) | Evidence |
|---|---|
| F1. Augmentation that never saw a fault gives little or no protection against slow additive faults | held-out drift: -1.2 to +1.1 pts vs undefended CNN, all intervals include 0 (3 datasets) |
| F2. It partly transfers to broadband noise | held-out noise: +6.4 to +11.4 pts vs undefended, but 21-29 pts below augmentation that saw noise |
| F3. It transfers to sparse impulsive faults | held-out spikes: within 0.7 pts of augmentation that saw spikes (UCI), +3.1 (MotionSense) |
| F4. A filter matched to the fault covers it without training examples | adaptive Kalman beats held-out augmentation under unseen noise (+11.8, +18.7 pts; n.s. on WISDM); baseline removal beats it under unseen drift on all 3 datasets |
| F5. The right match matters more than sophistication | median baseline removal fixes drift (+16.5 to +25.6 pts) where every Kalman model fails (at most +8.3) |
| F6. A filter that removes informative low-frequency content costs clean accuracy | highpass: -4.4 to -9.0 pts clean (CNN), up to -24.8 (CNN-LSTM) |
| F7. Accuracy tracks embedding stability, least for sparse faults | Spearman rho 0.64-0.74 overall; 0.89-0.95 noise; 0.05-0.20 spikes |
| F8. Augmentation that saw the fault is the strongest single defence on that fault | all datasets, noise and drift |

## 2. Mapping to Raman spectra

The axis is wavenumber instead of time; the faults have direct physical counterparts.

| Wearable fault | Raman fault | Simulation (per spectrum) | Matched filter (field standard) |
|---|---|---|---|
| Gaussian noise | shot and detector noise | additive Gaussian, SNR levels | Savitzky-Golay smoothing; RTS smoother |
| baseline drift | fluorescence background | smooth positive background: low-order polynomial or broad Gaussian/exponential, amplitude levels | asymmetric least squares (ALS) baseline; rolling median baseline |
| spikes | cosmic rays | narrow (1-3 bin) positive spikes, rate and magnitude levels | Hampel / median despiking |
| missing samples | dead or saturated detector pixels | zeroed (or clipped) bin runs | interpolation |

Severity is swept on a finer grid than in the wearables study (6 levels per fault) so that a
failure point can be located.

**Failure point.** For a model and fault, S10 is the lowest severity at which accuracy falls more
than 10 points below the same model's clean accuracy (linear interpolation between levels).

## 3. Predictions

All comparisons: 1D-CNN, test set, mean over seeds, 95% bootstrap intervals, Benjamini-Hochberg at 5%.
"Held-out augmentation" = trained on the other three faults; "full augmentation" = trained on all four.

- **P1 (F1, background).** On unseen fluorescence background, held-out augmentation is within 5 pts of
  the clean-trained model at the two highest severities, while full augmentation exceeds it by 10 pts or more.
- **P2 (F2, noise).** On unseen noise at the highest severity, held-out augmentation beats the clean
  model, but trails full augmentation by 10 pts or more.
- **P3 (F3, cosmic rays).** On unseen cosmic-ray spikes, held-out augmentation is within 3 pts of full
  augmentation at every severity.
- **P4 (F4, matched filter vs held-out augmentation).** At the highest severity, the clean model behind
  the matched filter beats held-out augmentation on unseen background (ALS) and on unseen noise
  (Savitzky-Golay or RTS), significantly in both cases.
- **P5 (F5, match over sophistication).** On background, ALS baseline removal beats every Kalman model in
  our set by 5 pts or more at the highest severity.
- **P6 (F6, removing informative content).** A highpass filter strong enough to remove the background
  costs 3 pts or more of clean accuracy, more than ALS does.
- **P7 (F7, mechanism).** Across all models and severities of the held-out experiment, Spearman rho
  between embedding cosine similarity and accuracy is at least 0.5; it is lowest for cosmic rays.
- **P8 (F8).** Full augmentation is the most accurate single defence on each fault at the highest severity.
- **P9 (failure points).** For background: S10(full augmentation) > S10(clean + ALS) > S10(held-out
  augmentation), and S10(held-out augmentation) is within one severity level of S10(clean model).
- **P10 (combination).** To be written from the wearable combination run (in progress) before the
  Raman runs start.

## 4. Comparison with the field's methods

Besides our 1D-CNN, the published Raman classifiers benchmarked by Sineesh & Kamsali (arXiv:2601.16107;
code: github.com/asineesh/Benchmark_Raman_DeepLearning) are evaluated under the same faults:
Deep CNN (Liu et al. 2017), SANet (Deng et al. 2021), RamanNet (Ibtehaz et al. 2023), a Transformer
(Liu et al. 2023), and the ResNet of Ho et al. (2019). The field's standard preprocessing chain
(despiking, Savitzky-Golay, ALS baseline, normalisation) is the classical baseline. The question is
whether the conclusions above hold for these stronger, Raman-specific architectures, not only for ours.

## 5. Datasets

- **Bacteria-ID** (Ho et al. 2019, Nature Communications; MIT license): 30 bacterial and yeast isolates;
  reference training set 2000 spectra per isolate; separately measured fine-tuning and test sets,
  100 spectra per isolate; two clinical sets. Released spectra are already background corrected
  (5th-order polynomial), so background faults are added synthetically, as in the wearables study.
  Checked on 2026-11-27 (inspection only, no training): reference 60000 x 1000, fine-tuning and test
  3000 x 1000 each, 30 balanced classes; 382-1792 cm-1 in 1000 bins; every spectrum min-max scaled to
  [0, 1]. Single spectra are noisy (1 s exposures; sd of first differences 0.14 in normalised units),
  and 4.4% of test spectra still contain at least one spike-like outlier. Simulated faults are therefore
  defined relative to this intrinsic noise, and each faulty spectrum is min-max rescaled again, as a
  real acquisition pipeline would do.
- **MLROD** (Berlanga et al. 2022, Earth and Space Science): mineral spectra under low-signal, dusty Mars
  conditions. Candidate second domain (planetary science); access and license to be checked.

## 6. Known limitations of the design

- Bacteria-ID has no subject/patient grouping in the reference sets; intervals are over spectra and
  seeds, which understates between-sample variance compared with the wearables study.
- Synthetic faults on preprocessed spectra; real raw spectra with natural faults would be a stronger test.
