# Findings (final run: Colab T4, commit b01ba45, 5 seeds)

Source of record: `results_colab/results/` (bundle from the one-go run). The earlier local run (`results_local/`, different tuned
preprocessing parameters, older GPU) is used only as a sensitivity check. Accuracy = subject-averaged over the 9 official test
subjects, mean of 5 seeds; "points" = percentage points; CIs = 95% bootstrap over subjects; "severe" = level 3.
**[verified]** = read directly from the result files; **[hypothesis]** = plausible mechanism not isolated by an experiment.

## 0. How stable are the results? (local vs Colab)

The two runs differ in one thing that matters: the validation tuner picked different Kalman and wavelet parameters
(local: adaptive q=0.2, alpha=1.0; fixed r=0.5; wavelet level 2. Colab: adaptive q=2.0, alpha=0.5; fixed r=0.1; wavelet level 1).
The validation scores of the competing candidates differ by 0.5-2 points, which is the size of the tuning noise itself
(6 validation subjects, one CNN per candidate). **[verified]**

| Claim | Local run | Colab run | Stable? |
|---|---|---|---|
| Butterworth helps noise (RF severe +23) | +23.3 | +23.1 | yes (same cutoff 12 Hz) |
| No step fixes drift | yes | yes | yes |
| Kalman adaptive on noise, mean over models/levels | +9.2 | +1.3 | **no: depends on tuned parameters** |
| Wavelet on noise | +10.7 | +3.0 | **no** |
| Adaptive Kalman best for spikes | +2.7 | +1.9 | yes in sign |
| Pre-pool plug-in is inert | within 0.1 | within 0.1 | yes |
| Post-pool trained helps all corruptions | +2.5 to +8.0 | +3.0 to +11.1 | yes |
| Post-pool trained beats training-free smoothers | yes | yes | yes |
| Pre-pool trained (fixed), noise | -0.5 | +7.1 | **no: sign flips** |

Reading: conclusions about *which signal filter wins on noise* depend on how strongly the Kalman/wavelet filter is tuned to smooth, and the
tuner cannot separate the candidates. Conclusions about post-pool training, the inert plug-in filter and the controls hold in both runs.

## 1. Main grid (3 models x 5 preprocessing x 13 conditions)

**Clean data.** RF 91.1, CNN 90.7, CNN-LSTM 89.7. Preprocessing changes clean accuracy by at most 1.1 points; significant only for
the CNN with Butterworth (-0.9) and wavelet (-1.1). **[verified]**

**F1 Noise.** Unfiltered severe-noise accuracy: RF 22.0, CNN 72.6, CNN-LSTM 69.5. Butterworth is best for every model:
RF +23.1 (CI 20.5 to 25.6), CNN +3.8 (2.5 to 4.9), CNN-LSTM +5.3 (4.3 to 6.4). Wavelet and Kalman help the RF (+16.0, +7.0/+5.8) but
barely the neural models (wavelet CNN +0.5, CNN-LSTM +0.1, not significant). **[verified]**
*Mechanism.* White noise has energy at all frequencies while body motion sits mostly below ~15 Hz, so a 12 Hz low-pass removes noise cheaply;
the RF's features (std, energy, band powers) are inflated directly by noise whereas convolutional filters average it out. **[hypothesis]**
*Caveat.* The size of the Kalman/wavelet benefit is a function of tuned smoothing strength (section 0).

**F2 Spikes.** Adaptive Kalman is best for all three models: RF +8.7 (7.5 to 9.7), CNN +3.8, CNN-LSTM +4.7. Wavelet is the worst for the
CNN (-3.5, CI -4.6 to -2.5). **[verified]**
*Mechanism.* The innovation gate skips outliers instead of spreading them; wavelet shrinkage with a universal threshold targets dense Gaussian noise. **[hypothesis; gate not ablated]**

**F3 Drift.** Unfiltered severe: RF 39.2, CNN 49.7, CNN-LSTM 47.9. No step helps by more than 0.7 points; wavelet hurts the CNN (-2.9, CI -3.9 to -2.1)
and CNN-LSTM (-2.5); Butterworth hurts the CNN (-2.4). **[verified]** The injected drift (0.2-1.2 cycles per window, ~0.08-0.47 Hz) lies below every
cutoff used, so these filters cannot remove it. **[verified by arithmetic]** Why they lower accuracy is not established. A detrending/high-pass step was not
part of the three studied families.

**F4 Missing samples.** Unfiltered severe: 84.6-88.3. The only clearly beneficial step is Butterworth for the CNN-LSTM (+2.0); the clearest harm is
Butterworth on the CNN (-3.3, CI -4.3 to -2.1). **[verified]**

**F5 Hypotheses.** 61 of 156 paired comparisons significant (36 help, 25 hurt) and signs depend on corruption, severity and model: H2 supported.
H3 (SNR is not a reliable proxy): across 36 (model, corruption, level) conditions the highest-SNR filter was also the most accurate in only 13; median
Spearman(SNR, accuracy) across filters 0.65; picking the highest-SNR filter costs 0.42 points on average (worst 3.2). In 2 of 144 cells a filter raised
SNR by >0.5 dB and lowered accuracy by >0.5 points. **[verified]** So SNR is an imperfect guide to the best filter and mostly right about the sign.
H4 (adaptive beats fixed Kalman): adaptive minus fixed averaged over models/levels: noise -0.4, drift +0.4, spikes +1.1, missing -0.5. Only the spike
advantage is consistent; the claim holds for spikes, not in general. **[verified]**

**Threats.** Synthetic corruptions; UCI-HAR is distributed already low-pass filtered; Butterworth/wavelet are zero-phase offline, Kalman is causal;
9 test subjects; tuner noise (section 0).

## 2. Kalman filtering on CNN features

Baseline v0 CNN on stitched-stream corruption: clean 90.1, noise 72.3, drift 49.1, missing 84.3, spikes 84.2. Severe-level change vs v0 (points; * = CI excludes 0):

| Variant | Clean | Noise | Drift | Missing | Spikes |
|---|---|---|---|---|---|
| V1 signal Kalman, fixed | +0.2 | +1.6 | -0.8 | -0.4 | -0.2 |
| V1 signal Kalman, adaptive | +0.2 | -2.5* | -1.2* | +1.4* | +4.4* |
| V2 pre-pool plug-in (fixed / adaptive) | 0.0 / 0.0 | -0.1* / -0.1* | -0.1 / -0.1* | 0.0 / 0.0 | 0.0 / 0.0 |
| V2 pre-pool trained, fixed | +0.5 | +7.1* | +3.8* | +0.8 | +3.1* |
| V2 pre-pool trained, adaptive | +0.2 | -2.1 | +0.6 | +0.8 | -0.9 |
| V3 post-pool plug-in, fixed | -0.4* | -0.2 | +2.0* | +0.6* | -0.4* |
| V3 post-pool plug-in, adaptive | 0.0 | 0.0 | +1.3* | +0.8* | 0.0 |
| V3 post-pool trained, fixed | +1.1* | +4.6* | +10.2* | +3.0* | +5.1* |
| V3 post-pool trained, adaptive | +1.1* | +6.3* | +11.1* | +3.9* | +5.7* |

**F6 The proposed ordering (pre-pool beats post-pool) is not supported.**
- Pre-pool plug-in is inert (|change| <= 0.1 point). After two pooling stages the map has 32 time steps and is already smooth. **[verified effect; mechanism hypothesis]**
- Pre-pool *trained* is unreliable: fixed +7.1 on noise but adaptive -2.1, and the local run gave -0.5 and -4.0. Between-run sign changes mean this variant's
  effect is not established. **[verified]**
- Post-pool *trained* helps every corruption in both runs and the clean case by about +1; largest on drift (+10 to +11), where every signal-level filter failed.

**F7 It is not generic smoothing.** Training-free smoothers of the same clean-trained CNN (EMA of probabilities, moving average, EMA of pooled features) change
accuracy by -1.0 to +2.5 points (EMA of probabilities: +0.6 noise, +0.95 drift, +0.55 spikes, +1.3 missing). Adaptive post-pool trained minus each control:
noise +2.9 to +4.1, drift +8.1 to +9.6, spikes +4.2 to +5.5, missing +1.9 to +2.9 (all CIs exclude 0); on clean data not significant against EMA controls.
The post-pool *plug-in* does no better than the controls (noise -2.2 to -3.4 below them). **[verified]**
*Caveat (confound).* The trained post-pool model also trains on sequences of 16 consecutive windows, which the controls and the baseline never see; "Kalman filter" and
"training on sequences" are not separated. Adaptive minus fixed post-pool trained: noise +1.7, drift +0.9, missing +0.9, spikes +0.6 is the part attributable to adaptive gain.

**F8 Plug-in post-pool filters pick almost no smoothing.** The validation tuner chose Q=3 (grid top, near pass-through); earlier diagnostics (3-epoch CNN, heavy smoothing)
showed accuracy falling to 27% because the filter smears across activity changes (activities change about every 11 windows). **[verified earlier, local]**

**F9 Complementary.** Signal-level adaptive Kalman: spikes +4.4, missing +1.4 but noise -2.5, drift -1.2; post-pool trained adaptive: positive on all four.

## 3. Corruption-aware training (new, 5 seeds)

Training on random corruptions (20% of runs clean) lifts the plain CNN a lot: vs clean-trained v0: noise +15.6 (13.3 to 18.3), drift +29.0 (26.0 to 31.9),
spikes +6.4, missing +4.8 (all CIs exclude 0), clean +1.3 (not significant). Absolute accuracy (clean/noise/drift/spikes/missing): aug CNN 91.4/87.9/78.1/90.6/89.0.
Against that stronger baseline, no Kalman variant helps robustly: the significant differences are post-pool adaptive on drift +1.5 (0.9 to 2.3) and signal-level adaptive on drift -1.7,
pre-pool adaptive on noise -2.4; everything else has CIs that include 0. **[verified]**
*Reading.* Most of the earlier feature-Kalman gain is recovered by training the plain CNN on corruptions. It answers the question left open by F6: the pre-pool failure of the adaptive
variant is not rescued by corruption-aware training either (noise -2.4). *Caveat:* training corruptions are the same family as the test corruptions, so this is not out-of-family robustness.

## 4. Literature comparison (official 21/9 split, final fit on all 21 training subjects)

| Method | Pooled acc. | Note |
|---|---|---|
| Anguita et al. 2013, SVM, 561 features | 96.0 | published |
| Xia et al. 2020, LSTM-CNN | 95.78 | published; 22 training subjects (not the official split) |
| Ronao & Cho 2016, 1D convnet | 94.79 | published (95.75 with FFT); split not confirmed from full text |
| Ours, SVM on 561 official features | 95.62 | reproduces Anguita within 0.4 points |
| Ours, Random Forest (~160 features) | 93.50 | 5 seeds, SD 0.19 |
| Ours, CNN-LSTM | 92.77 | 5 seeds |
| Ours, 1D-CNN | 91.27 mean (median 92.64) | one seed (4) collapsed to 84.56; other seeds 92.6-93.4 |

Our pipeline reproduces the classical benchmark, so the evaluation is sound. Our deep models are 2-4 points under the published ones; we do not tune them to close the gap and
note that the authors report a single run each. Metric difference: ours also reports subject-averaged accuracy (CNN 90.7, CNN-LSTM 92.1, RF 93.2, SVM 95.3).

## 5. What to say in the report (one paragraph)

Preprocessing helps only where its assumptions match the corruption: low-pass filtering for white noise (strong for the RF, modest for neural models), outlier gating for spikes, nothing for
drift or missing samples. Kalman filtering of CNN features works only as a post-pool layer trained end to end, where it improves all four corruptions, beats training-free smoothing and beats
every signal-level filter on drift; but a plain CNN trained on corruptions closes almost all of the gap, and the pre-pool placement the proposal favoured does not work. Signal-level Kalman results
depend on tuning noise and should be read as such.

## 6. Figures/tables
Fig 1 `assets/fig_accuracy_vs_severity.png`; Fig 2 `fig_delta_heatmap.png`; Fig 3 `fig_snr_vs_accuracy.png`; Fig 4 `fig_kf_delta_heatmap.png`; tables in `results_colab/results/analysis*/`.
