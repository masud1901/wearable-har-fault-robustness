# Findings: draft written analysis (from the LOCAL run, 5 seeds)

Status: every number below comes from the local run in `results_local/`. When the Colab bundle arrives, re-check
each number (GPU runs vary slightly) and fill in the two stages not yet run at full scale (corruption-aware training,
full literature comparison). Statements marked **[verified]** were checked directly in the data or by a diagnostic;
**[hypothesis]** marks a plausible mechanism that no experiment here isolates.

Conventions: accuracy is subject-averaged over the 9 official test subjects and the mean of 5 seeds; "points" = percentage
points; CIs are 95% bootstrap intervals over subjects; "severe" = level 3 of a corruption; "paired" = the same subjects and
the same corrupted windows with and without the step.

---

## 1. Main grid: 5 preprocessing options x 3 models x 13 conditions

### Table 1 / Figure 1 (accuracy vs severity), Figure 2 (paired change heatmap)

**Clean data.** The three models are equivalent: Random Forest 91.1%, 1D-CNN 90.8%, CNN-LSTM 90.0%. No preprocessing step
changes clean accuracy by more than 1.2 points; the change is significant only for the CNN with adaptive Kalman (-1.2) and
with wavelet (-1.0). **[verified]** So filtering has a small but non-zero price on undamaged data for the CNN.

**F1. Gaussian noise is where preprocessing pays off, and it pays off most for the Random Forest.**
Unfiltered severe-noise accuracy: RF 22.1%, CNN 71.5%, CNN-LSTM 69.6%. The best step raises the RF to 58.5% (wavelet) and
56.8% (adaptive Kalman), i.e. +36 and +35 points; the CNN-LSTM gains up to +15.8 (adaptive Kalman, 85.4%), the CNN up to
+11.4 (adaptive Kalman, 82.9%). **[verified]**
*Why.* White noise adds energy at all frequencies, whereas most body-motion energy lies below about 15 Hz (the UCI-HAR
authors report 99% below 15 Hz), so low-pass, wavelet shrinkage and Kalman smoothing remove noise without removing much
signal. The RF is the most fragile because its inputs are window statistics (standard deviation, MAD, energy, spectral
band energies, entropy) that white noise inflates directly; the convolutional models learn filters that average noise
out. **[hypothesis, consistent with the RF-vs-CNN contrast]**
*Caveat.* Noise is Gaussian and white; real sensor noise is often coloured.

**F2. Spikes: adaptive Kalman is the most consistent, wavelet is not.** Severe spikes: unfiltered RF 75.0% -> 89.6% with
adaptive Kalman; wavelet gives +1.2 (not meaningful); CNN 82.7% -> 89.1% (adaptive Kalman) and 87.6% (Butterworth).
**[verified]**
*Why.* The adaptive filter skips measurements whose normalised innovation is large, which discards isolated outliers
rather than smoothing them into neighbours; a low-pass filter spreads a spike over several samples. Wavelet shrinkage with a
universal threshold is designed for dense Gaussian noise, not sparse impulses. **[hypothesis: the gate is not ablated here]**

**F3. Baseline drift: no step helps, and several hurt.** Severe drift: unfiltered RF 39.2%, CNN 51.1%, CNN-LSTM 48.6%.
Averaged over models and levels every filter is slightly negative on drift (Butterworth -0.7, Kalman fixed -1.1, wavelet -1.3,
Kalman adaptive -1.7 points). The worst case is the CNN with wavelet at severe drift: -4.4 points (95% CI -5.7 to -3.0).
**[verified]**
*Why.* The injected drift is a sinusoid with 0.2-1.2 cycles per 128-sample window, i.e. about 0.08-0.47 Hz at 50 Hz. This lies
below every cutoff used (Butterworth 12 Hz; wavelet level-2 detail bands), so these filters cannot remove it. **[verified by
arithmetic]** Why they then lower accuracy is not established: one possibility is that a model trained on filtered data relies
on slowly varying components that drift corrupts more. **[hypothesis, untested]**
*Caveat.* A high-pass or detrending step was not in the study's three preprocessing families, so "preprocessing cannot fix
drift" applies to these three steps only.

**F4. Missing samples barely matter, and filtering does little about them.** Severe loss (30% of a window per channel,
zero-filled, no mask): unfiltered 86.4-88.3% across models. Steps change this by at most about +/-3 points; the one clear
harm is adaptive Kalman on the CNN-LSTM (-3.3 points, CI -4.9 to -1.8). **[verified]** The Kalman filters see a zero run as
a legitimate measurement of "zero"; that is the plausible reason they cannot help. **[hypothesis]**

**F5. Hypothesis checks from the proposal.**
- *H2 (effect depends on corruption type, severity and model):* supported. 76 of 156 paired comparisons are significant
  (40 help, 36 hurt), and the sign flips between corruption types for the same step. **[verified]**
- *H3 (better signal quality does not always mean better recognition):* only weakly supported. Across the 36
  (model, corruption, level) conditions the filter with the highest SNR was also the most accurate in 18; the median Spearman
  correlation between SNR and accuracy across filters is 0.80; choosing the highest-SNR filter costs 0.85 points on average
  (worst case 18.2 points: RF, level-2 noise, Butterworth vs wavelet). In no case (0 of 144 cells) did a filter raise SNR by
  more than 0.5 dB and also lower accuracy by more than 0.5 points. **[verified]** So reconstruction quality is a decent
  proxy *for the sign* of the effect, an imperfect proxy for *which filter is best*. This contradicts the stronger
  statement in the hypothesis, and the report should say so.
- *H4 (adaptive filter beats fixed when errors vary):* partly. Adaptive minus fixed Kalman, averaged over models and levels:
  noise +3.3, spikes +0.9, drift -0.5, missing -0.7 points. By model: RF +2.2, CNN-LSTM +0.3, CNN -0.2. **[verified]** The
  advantage is concentrated in noise and in the Random Forest.

**Threats to validity for section 1.** Synthetic corruptions; UCI-HAR is distributed already low-pass filtered (so it is
cleaner than raw sensor data); Butterworth and wavelet are offline/zero-phase while the Kalman filters are causal;
tuning was coarse (re-running identical settings moved validation scores by about 0.5 points) so near-ties between steps
should not be over-read; with 9 test subjects the intervals are wide.

---

## 2. Kalman filtering of CNN features (the original variant)

All variants below use the same 1D-CNN and are evaluated on stream-level corruption (overlapping windows share the same
noise), paired against the plain CNN (clean-trained): 74.0% noise, 50.3% drift, 83.0% missing, 84.6% spikes, 90.5% clean.

### Table 2 / Figure 3: change vs the plain CNN at severe level (points)

| Variant | Noise | Drift | Missing | Spikes | Clean |
|---|---|---|---|---|---|
| V1 signal-level Kalman, fixed | +7.2 | -0.7 | +2.4 | +4.2 | +0.4 |
| V1 signal-level Kalman, adaptive | +9.1 | -1.8 | +0.1 | +3.3 | -1.7 |
| V2 pre-pool plug-in (fixed / adaptive) | -0.0 / -0.1 | -0.0 / -0.1 | 0.0 / -0.0 | -0.1 / -0.1 | -0.1 / 0.0 |
| V2 pre-pool trained, fixed | -0.5 | -1.5 | +3.9 | -1.7 | 0.0 |
| V2 pre-pool trained, adaptive | -4.0 | -3.3 | +2.5 | -3.3 | +0.1 |
| V3 post-pool plug-in, fixed | -0.1 | +1.9 | +0.5 | -0.2 | -0.4 |
| V3 post-pool plug-in, adaptive | -0.1 | +1.9 | +1.0 | +0.1 | -0.1 |
| V3 post-pool trained, fixed | +2.5 | +7.2 | +2.3 | +4.0 | +0.3 |
| V3 post-pool trained, adaptive | +5.4 | +8.0 | +3.8 | +4.9 | -0.3 |

**F6. The proposal's hypothesis (filtering before pooling beats filtering after pooling) is not supported; the opposite holds.**
- *Pre-pool plug-in is inert* (changes within 0.1 points everywhere). A diagnostic confirms the stage is active: it changes
  at most 3% of predictions at any Q. **[verified]** After two pooling stages the feature map has only 32 time steps and is
  already smooth, so there is little left to filter. **[hypothesis]**
- *Pre-pool trained end to end hurts under noise, drift and spikes* (-4.0 to -3.3 for the adaptive version). The model was
  trained on clean data only, and the filter's parameters co-adapt to clean features. **[hypothesis; the corruption-aware
  training experiment tests exactly this and will confirm or refute it]**
- *Post-pool trained end to end helps in all four corruptions and never significantly hurts*, with the largest gain on drift
  (+8.0), the corruption that every signal-level filter failed on.

**F7. The post-pool gain is not generic temporal smoothing.** The control smooths the same clean-trained CNN across
consecutive windows with no Kalman filter and no training (causal EMA of probabilities, moving average, EMA of pooled
features; strength tuned on validation subjects). Those controls change accuracy by only -1.1 to +1.5 points
(for example EMA of probabilities: +0.2 noise, +0.6 drift, +0.6 spikes, +1.0 missing). The trained post-pool Kalman minus the
best-matching control is +2.5 to +8.7 points on noise, drift and spikes (all intervals exclude 0); on clean data the
difference is not significant. **[verified]**
*Reading.* What produces the gain is training the network with the filter in the loop, not smoothing outputs after the fact.
*Caveat.* The trained variant also sees sequences of 16 consecutive windows during training, so it learns from temporal context
that the controls never see; "Kalman filter" and "training on sequences" are confounded. The fixed-gain trained variant
(+2.5 / +7.2 / +4.0 on noise / drift / spikes) approximates "trained with a constant-gain temporal filter", and the
adaptive version adds a further +2.9 (noise), +0.8 (drift), +1.5 (missing), +0.9 (spikes) over it, which is the part
attributable to adaptivity. **[verified]**

**F8. Post-pool plug-in filters choose almost no smoothing.** The validation tuner picks Q=3 (the top of the grid, close to
pass-through) for post-pool. A diagnostic on a briefly trained (3-epoch) CNN shows why: with heavy smoothing (Q=1e-4) 68% of
predictions change and accuracy falls to 27%, because activities change about every 11 windows and the filter smears across the change. **[verified]** This is
also a limitation of the whole post-pool idea: it assumes the activity persists. A filter that never resets (we reset only at
subject boundaries, never on labels) pays at every activity change.

**F9. Signal-level and post-pool filtering are complementary.** Signal-level adaptive Kalman wins on noise (+9.1 vs +5.4);
post-pool trained wins on drift (+8.0 vs -1.8), spikes (+4.9 vs +3.3) and missing samples (+3.8 vs +0.1). **[verified]**

**Threats to validity for section 2.** Corruption here is applied to the stitched continuous stream (shared across
overlapping windows); the neural variants were trained on clean data only in this table; the baseline CNN is not given
temporal context, so V3 is not like-for-like with it in what it may exploit; selecting the best epoch on 6 validation subjects
is noisy (validation accuracy swings 0.89-0.93 between epochs).

---

## 3. Pending (Colab run)
- **Corruption-aware training** of the same variants with a matched corruption-trained CNN, to test the explanation in F6 and to
  see whether a noise-trained CNN closes the gap to Kalman. Report that the training corruption family overlaps the test family.
- **Literature comparison.** Final fit on all 21 training subjects (the local smoke test already shows the Random Forest rises
  from about 89.5% on 13 training subjects to 93.5%), pooled accuracy as in the papers, plus an SVM on the 561 official features.
  Published settings and differences are recorded in `docs/literature_comparison_notes.md`.

## 4. Figure/table checklist for the report
Each item needs: a caption, one sentence on what it shows, one on the mechanism, one on the caveat (as above).
1. Fig 1 accuracy vs severity (3 models x 4 corruptions x 5 preprocessing, CIs).
2. Fig 2 paired-change heatmap vs no preprocessing (stars = CI excludes 0).
3. Fig 3 SNR vs accuracy scatter (supports/limits H3, see F5).
4. Table severe-level accuracy (CSV + LaTeX generated).
5. Table 2 / Fig 4 feature-space variants vs plain CNN, with the context-controlled version.
6. Table controls vs post-pool Kalman (head-to-head).
7. Table literature comparison with setting differences.
