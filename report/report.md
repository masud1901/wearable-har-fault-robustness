# When Does Filtering Help Wearable Activity Recognition? Preprocessing and Kalman Filtering in Signal Space and Feature Space under Sensor Corruption

**Md Akmol Masud**
ELEC872: AI and Interactive Systems, 2026
Code: https://github.com/masud1901/wearable-har-fault-robustness

---

## Abstract

Wearable inertial sensors suffer from noise, baseline drift, spikes and missing samples, and cleaning the signal before classification is common practice. We ask when it actually helps. On UCI-HAR with strictly subject-wise evaluation, we cross three preprocessing steps (Butterworth low-pass filtering, Kalman filtering with fixed and blind-adaptive gain, and wavelet denoising) with three recognisers (a Random Forest on hand-crafted features, a 1D-CNN and a CNN-LSTM) under four synthetic corruptions at three severities, never telling a model the severity. Over five seeds, with 95% bootstrap intervals over test subjects, we find that preprocessing helps only when its assumption matches the corruption: a 12 Hz low-pass filter is the most reliable fix for Gaussian noise (Random Forest 22.0% to 45.1%), the adaptive Kalman filter is the best step for spikes (+3.8 to +8.7 points), and no step helps with drift or missing samples. The effect of the Kalman and wavelet steps on noise depends on how they are tuned, and the tuner cannot separate near-tied candidates. We also study a Kalman filter on CNN features. Applied before pooling (along time inside a window) it is inert as a plug-in and unreliable when trained; applied after pooling (across consecutive windows) and trained end to end, it improves all four corruptions (up to +11.1 points on drift) and beats training-free smoothing controls by 2 to 10 points. However, a plain CNN trained on random corruptions gains +15.6 points on noise and +29.0 on drift, and against that baseline almost no Kalman variant adds a robust gain. An SVM on the 561 official features reproduces the published 96% benchmark within 0.4 points (95.6%), while our deep models are 2 to 4 points below published deep results. We report these outcomes, their confounds and their limits.

**Keywords:** human activity recognition, Kalman filter, sensor corruption, robustness, UCI-HAR, preprocessing

---

## 1. Introduction

### 1.1 Motivation

Human activity recognition (HAR) from smartphone and wearable inertial sensors is used in health monitoring, fitness tracking and context-aware interaction. Real sensors are imperfect. They add noise, drift slowly with temperature and orientation, produce outliers, and drop samples when buffers overflow or radios fail. A standard response is to clean the signal before classification, usually with a low-pass filter, a wavelet denoiser or a Kalman filter. The assumption behind this is that a cleaner signal gives a better classifier. That assumption is not guaranteed: filters remove information as well as noise, they were designed for specific noise models, and modern classifiers (especially neural networks) can learn to ignore some corruption by themselves. Studies in other domains show that denoising can fail to help, or even hurt, downstream recognition [13, 14].

### 1.2 Problem statement

We study two questions.

1. **When does preprocessing help?** For which corruption types, severities and recognisers does a given preprocessing step improve recognition accuracy, and when does it make no difference or make things worse?
2. **Where should a Kalman filter act?** A Kalman filter is a recursive estimator that weighs a prediction against a measurement. It is normally applied to the raw signal. We ask whether it works better inside a neural recogniser, on learned CNN features, and which placement matters: before pooling (along time inside one window) or after pooling (across consecutive windows of the same wearer).

### 1.3 Contributions

- A controlled evaluation of three preprocessing steps (with a no-filter baseline) across three recognisers, four corruption types and three severities, with subject-wise evaluation, five seeds, subject-level bootstrap intervals and paired comparisons. The severity of a corruption is never given to a model. Reconstruction quality (SNR) is reported separately and tested as a predictor of accuracy.
- A feature-space Kalman filter for a CNN in two placements (pre-pool and post-pool), as a plug-in on a trained network and as a layer trained end to end, with a learned gain (fixed or blind-adaptive).
- Attribution controls that the proposal did not originally include: training-free temporal smoothing of the same network, and corruption-aware training of the baseline, to separate "Kalman filtering" from "temporal context" and from "training on damaged data".
- A comparison with three published UCI-HAR results with the settings differences stated, and a sanity check of our evaluation pipeline against the classical 561-feature SVM benchmark.
- An honest account of what is not stable: the tuned Kalman and wavelet gains differ between two runs, and we report both.
- Public code that reproduces every number in one run.

---

## 2. Literature Review and Background

### 2.1 HAR on UCI-HAR

The UCI-HAR dataset [9] contains smartphone accelerometer and gyroscope recordings of 30 volunteers performing six activities (walking, walking upstairs, walking downstairs, sitting, standing, laying), segmented into 2.56 s windows (128 samples at 50 Hz) with 50% overlap. The dataset provides a subject-disjoint split (21 training and 9 test subjects) and 561 hand-crafted features. The original authors report 96% accuracy with a one-vs-all multiclass SVM with a Gaussian kernel on these features, computed from signals already median- and Butterworth-filtered [9]. Ronao and Cho [10] train a deep one-dimensional convolutional network on raw signals and report 94.79% on the test set (95.75% when temporal FFT information is added). Xia et al. [11] stack an LSTM before convolutional layers with global average pooling and report 95.78% (95.80% in their results section), using 22 training subjects rather than the official 21, so their number is not strictly comparable to the others. Hybrid convolutional-recurrent architectures were also popularised for wearable activity recognition by Ordóñez and Roggen [12]. Our three recognisers follow these families: hand-crafted features with an ensemble classifier (Random Forest [4]), a convolutional network, and a convolutional-recurrent network (using LSTM [5]).

### 2.2 Classical preprocessing

Three preprocessing families are standard for inertial signals.

- **Low-pass filtering.** The Butterworth filter [2] has a maximally flat passband. Because most body-motion energy lies below about 15 Hz (the UCI-HAR authors apply a 20 Hz third-order Butterworth filter), a low-pass filter suppresses broadband noise at little cost. Zero-phase (forward-backward) filtering avoids phase distortion but is non-causal.
- **Kalman filtering.** The Kalman filter [1] recursively combines a process model with noisy measurements, with a gain set by the ratio of process to measurement uncertainty. A random-walk model per channel is a simple causal smoother, and an adaptive variant sets the measurement uncertainty from the data and can reject outliers by gating on the innovation.
- **Wavelet denoising.** Wavelet shrinkage [3] thresholds wavelet detail coefficients so that small coefficients (assumed to be noise) are removed. The universal threshold is designed for dense Gaussian noise.

These methods rest on assumptions about the corruption. Low-pass filtering assumes broadband noise, wavelet shrinkage assumes dense Gaussian noise, and a Kalman filter assumes the signal follows its process model. This predicts that none of them should address slow drift (below every cutoff) or missing samples, a prediction we test.

### 2.3 Denoising does not always help recognition

Studies outside HAR report that cleaner inputs do not always improve downstream performance. A systematic study of speech enhancement for medical speech recognition found that denoising can hurt recognition [13]; task-oriented denoising of low-SNR video [14] and low-dose CT [15] argue that denoisers should be judged on the downstream task rather than on reconstruction quality. Xie et al. [8] place denoising operations inside the network, on features, to improve adversarial robustness. We take from this literature two design decisions: evaluate each step by recognition accuracy against a no-filter baseline, and treat signal quality (SNR) as context whose predictive value is itself tested.

### 2.4 Kalman filtering combined with learned models

Deep Kalman Filters [6] combine a state-space structure with neural networks for sequential data, and KalmanNet [7] keeps the Kalman filter structure but learns the gain with a recurrent network. These works place learned components inside a filtering recursion. Our feature-space variant is simpler: we leave the CNN in place and insert a Kalman recursion on its intermediate features, with a learnable process noise and either a constant or a data-derived measurement noise. To our knowledge, the pre-pool versus post-pool comparison for HAR under controlled sensor corruption, with matching training-free and corruption-aware controls, is new.

### 2.5 Positioning

Prior HAR work reports accuracy on clean data. We instead measure robustness to specific corruptions, per filter and per model, with intervals and paired tests, and compare against published clean-data accuracy for context. The literature suggests that filters are targeted and that denoising can fail; our contribution is to quantify that on HAR, and to test an in-network placement of the Kalman filter against strong controls.

---

## 3. Methodology

### 3.1 Overview

Each window of raw inertial signals (9 channels: body acceleration, body gyroscope, total acceleration, each in x, y, z; 128 samples) is corrupted, optionally preprocessed by one of three steps, and classified by one of three models. Preprocessing uses only the corrupted window: it never sees the clean signal, a label, a mask of missing samples or the severity. Models are trained on preprocessed clean training data and tested on preprocessed corrupted test data (the "matched" protocol: the same preprocessing step is applied at training and test time).

### 3.2 Preprocessing (three steps plus baseline)

1. **Butterworth low-pass.** A fourth-order zero-phase low-pass filter along time (cutoff chosen on validation subjects; 12 Hz in the final run).
2. **Kalman filter on the raw signal.** A per-channel random-walk model with state x_t, process variance Q and measurement variance R:
   P⁻ = P + Q, K = P⁻ / (P⁻ + R), x_t = x_{t-1} + K (z_t − x_{t-1}), P = (1 − K) P⁻.
   - *Fixed:* one global (Q, R).
   - *Adaptive:* R is estimated per window and channel from the observed signal only, as (α σ̂)² where σ̂ is the median absolute deviation of first differences divided by 0.6745√2 (exact for white noise); measurements whose normalised innovation exceeds 4 are skipped (K = 0), so isolated outliers are discarded instead of smoothed into their neighbours.
3. **Wavelet denoising.** Soft thresholding of detail coefficients of a Daubechies-4 decomposition, with the noise scale estimated blindly from the finest detail band and the universal threshold scaled by a tuned factor.

All hyper-parameters are chosen on validation subjects only (Section 4.4). The baseline applies no preprocessing.

### 3.3 Recognition models (three, implemented by us)

- **Random Forest** (300 trees) on about 160 hand-crafted features computed from the (corrupted, preprocessed) window itself: per-channel mean, standard deviation, minimum, maximum, MAD, interquartile range, energy, skewness, kurtosis, mean-crossing rate, dominant frequency, band energies in four frequency bands, spectral entropy, plus per-sensor magnitude area and inter-axis correlations. We do not use the dataset's precomputed 561 features, because those exist only for clean signals.
- **1D-CNN.** Five convolutional layers (kernel 5; 64, 64, 128, 128, 128 channels) with two max-pooling stages, global average pooling and a linear head.
- **CNN-LSTM.** Three convolutional layers with two max-pooling stages, a one-layer LSTM (128 units) over the remaining time axis, dropout 0.3 and a linear head.

Neural models are trained with Adam [19] (learning rate 10⁻³, batch size 64) for at most 30 epochs, keeping the epoch with the best validation-subject accuracy.

### 3.4 Kalman filtering on CNN features (the original variant)

The 1D-CNN's trunk produces a feature map of 128 channels by 32 time steps, which pooling reduces to a 128-dimensional vector. We insert a random-walk Kalman recursion at two places, shown with the signal-level reference in Figure 1.

- **Pre-pool.** The filter runs along the 32 time steps of the feature map inside one window.
- **Post-pool.** The filter runs on the pooled vector across consecutive windows of one wearer's stream (order in time), reset only at wearer boundaries and never on labels.

The formulation is scale-free: in the *fixed* mode R = 1 and the gain depends only on Q; in the *adaptive* mode R = α · r² / r̄², where r² is the window's own squared mean absolute first difference along time (a blind roughness proxy) and r̄² is a reference computed from clean training windows only. Q is learned per channel, α is learned in the adaptive mode.

Each variant is evaluated two ways. As a **plug-in**, the filter is added to a CNN already trained without it, with (Q, α) chosen on validation data. As **trained end to end**, the CNN and the filter parameters are trained together (post-pool variants are trained on sequences of 16 consecutive windows).

Variants: V0 plain CNN; V1 CNN on a Kalman-filtered signal (the signal-level reference, same recursion as Section 3.2); V2 pre-pool (plug-in or trained; fixed or adaptive); V3 post-pool (plug-in or trained; fixed or adaptive).

![Figure 1](../assets/fig_kalman_placements.png)
*Figure 1: where the Kalman filter acts. V1 filters the raw signal; V2 filters the feature map along time before pooling; V3 filters the pooled vectors across consecutive windows of one wearer. Orange boxes are Kalman stages.*

### 3.5 Controls added to attribute effects

- **Training-free temporal smoothing** of the same clean-trained CNN: a causal exponential moving average of the class probabilities, a causal moving average of probabilities over the last w windows, and a causal EMA of the pooled features (strength tuned on validation subjects). If post-pool Kalman filtering only helps because neighbouring windows share an activity, these controls should match it.
- **Corruption-aware training.** The CNN and the feature-space variants are retrained on random corruptions: each epoch, every stitched run of consecutive windows is corrupted with a randomly chosen type and severity (20% of runs left clean), without telling the model. Selection uses the mean of clean and corrupted validation accuracy. This tests whether the failures and gains above come from training on clean data only. The training corruption family overlaps the test family; this is not out-of-family robustness.

---

## 4. Experimental Setup

### 4.1 Data and protocol

We use the UCI-HAR raw inertial signals: 10,299 windows from 30 wearers (7,352 in the official training part, 2,947 in the test part), 9 channels, 128 samples, 50 Hz, six activities. Evaluation is strictly **subject-wise**: the 9 official test subjects are used for testing in every run. The 21 official training subjects are split per seed into 15 training and 6 validation subjects. Channel normalisation (mean and standard deviation) uses the training subjects only. No subject appears in more than one of train, validation and test.

### 4.2 Corruptions

Each type is applied at three severities to the standardised signal (units are standard deviations of the normalised signal). Severity is never given to any model.

| Type | Mild | Moderate | Severe |
|---|---|---|---|
| Gaussian noise (SNR) | 15 dB | 5 dB | 0 dB |
| Baseline drift (sinusoid amplitude; 0.2 to 1.2 cycles per window, random phase) | 0.25 | 0.75 | 1.5 |
| Spikes (rate per sample, magnitude std) | 0.002, 2 | 0.01, 3 | 0.03, 4 |
| Missing samples (fraction of window lost per channel, zero-filled, no mask) | 5% | 15% | 30% |

The random generator depends only on (seed, condition), so every preprocessing step and model sees the identical corrupted test set and comparisons are paired. For the feature-space experiments, overlapping 50%-overlap windows would otherwise carry independent corruption on shared samples, so consecutive windows are stitched back into continuous runs (using raw samples only; runs are label-pure with a median of about 11 windows), corrupted once and re-windowed.

### 4.3 Experimental design

- **Main grid:** 5 preprocessing options (none + 4: Butterworth, Kalman fixed, Kalman adaptive, wavelet) × 3 models × 13 conditions (clean + 4 types × 3 severities) × 5 seeds.
- **Feature-space experiments:** 11 variants (V0, V1 fixed/adaptive, V2 and V3 each with plug-in/trained × fixed/adaptive) × 13 conditions × 5 seeds, plus controls and corruption-aware retraining.
- **Literature comparison:** a final fit on all 21 training subjects (epochs chosen from the matching validation run), tested on the 2,947 official test windows.
- Seeds 0 to 4 change the train/validation split, network initialisation and training order.

### 4.4 Hyper-parameter selection

Preprocessing parameters are chosen once (seed 0) on the validation subjects with a small 1D-CNN trained for 20 epochs per candidate, scoring the mean of clean validation accuracy and accuracy on a mid-severity mixture of the four corruptions. Grids: Butterworth cutoff {3, 5, 8, 12, 16} Hz; fixed Kalman Q ∈ {0.2, 0.5, 1, 2} × R ∈ {0.1, 0.5, 2}; adaptive Kalman Q ∈ {0.2, 0.5, 1, 2} × α ∈ {0.25, 0.5, 1}; wavelet level {1, 2, 3} × threshold scale {0.5, 1, 1.5}. Selected in the final run: cutoff 12 Hz; fixed (Q, R) = (0.5, 0.1); adaptive (Q, α) = (2.0, 0.5); wavelet level 1, scale 1.5. No test data is used for any choice.

### 4.5 Metrics and statistics

The headline metric is **subject-averaged accuracy**: accuracy is computed per test subject and averaged over the 9 subjects (macro-F1 is reported alongside in the released tables). Intervals are 95% bootstrap intervals over test subjects. Paired effects are mean differences against the no-preprocessing baseline on the same subjects, corruptions and seeds; a difference is called significant when its interval excludes zero. Because the 9 test subjects give wide intervals, near-ties should not be over-read. For the literature comparison we also report pooled window-level accuracy, the metric used in the published papers.

### 4.6 Implementation

Python, PyTorch, scikit-learn, NumPy/SciPy and PyWavelets [16, 17, 18]. All experiments ran in one automated run on a Google Colab Tesla T4 GPU (commit `b01ba45`); every number in this report comes from that run unless stated otherwise (Section 5.6 reports an earlier run as a sensitivity check).

---

## 5. Results and Analysis

Accuracy is subject-averaged over the 9 test subjects and the mean of five seeds; "points" are percentage points; "severe" is the third severity level.

### 5.1 Main grid: when does preprocessing help?

![Figure 2](../assets/fig_accuracy_vs_severity.png)
*Figure 2: accuracy versus corruption severity for each model (rows), corruption (columns) and preprocessing step (colours); bands are 95% bootstrap intervals over subjects.*

**Table 1: accuracy (%) at the severe level, and clean**

| Model | Preprocessing | Clean | Noise | Drift | Spikes | Missing |
|---|---|---|---|---|---|---|
| RF | none | 91.1 | 22.0 | 39.2 | 74.9 | 88.3 |
| RF | Butterworth | 91.1 | **45.1** | 39.3 | 83.3 | 88.6 |
| RF | Kalman fixed | 91.1 | 29.0 | 38.5 | 78.0 | 88.6 |
| RF | Kalman adaptive | 91.3 | 27.7 | 39.3 | **83.6** | 88.3 |
| RF | Wavelet | 91.1 | 37.9 | 38.5 | 76.7 | 88.8 |
| CNN | none | 90.7 | 72.6 | 49.7 | 85.6 | 87.2 |
| CNN | Butterworth | 89.8 | **76.3** | 47.2 | 86.2 | 84.0 |
| CNN | Kalman fixed | 90.7 | 75.0 | 50.4 | 86.2 | 86.9 |
| CNN | Kalman adaptive | 90.2 | 73.7 | 49.6 | **89.5** | 86.1 |
| CNN | Wavelet | 89.6 | 73.0 | 46.7 | 82.1 | 85.7 |
| CNN-LSTM | none | 89.7 | 69.5 | 47.9 | 83.8 | 84.6 |
| CNN-LSTM | Butterworth | 89.9 | **74.8** | 47.8 | 86.8 | 86.6 |
| CNN-LSTM | Kalman fixed | 90.1 | 70.1 | 46.0 | 86.8 | 86.4 |
| CNN-LSTM | Kalman adaptive | 89.6 | 72.3 | 47.5 | **88.5** | 84.9 |
| CNN-LSTM | Wavelet | 89.5 | 69.5 | 45.3 | 83.7 | 85.8 |

![Figure 3](../assets/fig_delta_heatmap.png)
*Figure 3: paired change in accuracy versus no preprocessing (points); stars mark intervals that exclude zero.*

**Clean data.** The three models are equivalent (91.1, 90.7 and 89.7%). Preprocessing changes clean accuracy by at most 1.1 points, and significantly only for the CNN with Butterworth (−0.9) and wavelet (−1.1). Preprocessing therefore carries a small cost on undamaged data for the CNN.

**Noise.** The low-pass filter is the best step for all three models: Random Forest +23.1 points (95% CI 20.5 to 25.6), CNN +3.8 (2.5 to 4.9), CNN-LSTM +5.3 (4.3 to 6.4). Wavelet and Kalman filtering help the Random Forest (+16.0 for wavelet, +7.0 and +5.8 for the fixed and adaptive Kalman) but have little effect on the neural models (wavelet: CNN +0.5, CNN-LSTM +0.1, not significant). *Interpretation.* White noise has energy at all frequencies, while body motion is concentrated below about 15 Hz, so a 12 Hz low-pass filter removes much noise at little cost. The Random Forest benefits most because its features (standard deviation, energy, band powers, entropy) are inflated directly by noise, whereas convolutional filters average noise out. This mechanism is plausible and consistent with the Random Forest–neural contrast, but we did not isolate it with a dedicated experiment.

**Spikes.** The adaptive Kalman filter is the best step for every model: Random Forest +8.7 (7.5 to 9.7), CNN +3.8 (2.5 to 4.9), CNN-LSTM +4.7 (3.7 to 5.7). Wavelet is the worst for the CNN (−3.5; −4.6 to −2.5). *Interpretation.* The innovation gate skips a measurement that is far from the prediction, so an isolated outlier is discarded rather than smoothed into its neighbours, whereas a low-pass filter spreads a spike over several samples and wavelet shrinkage with a universal threshold targets dense Gaussian noise rather than sparse impulses. We did not ablate the gate.

**Drift.** No step helps by more than 0.7 points, and several hurt: wavelet −2.9 for the CNN (−3.9 to −2.1) and −2.5 for the CNN-LSTM, Butterworth −2.4 for the CNN (−3.0 to −1.7). The injected drift has 0.2 to 1.2 cycles per 128-sample window, i.e. about 0.08 to 0.47 Hz at 50 Hz. This is below every cutoff used, so these filters cannot remove it. Why filtering lowers accuracy is not established by our experiments. A detrending or high-pass step is not among the three studied families, so "preprocessing cannot fix drift" applies to these three steps only.

**Missing samples.** Unfiltered severe accuracy is 84.6 to 88.3%. The Butterworth filter helps the CNN-LSTM (+2.0; 1.1 to 3.1) but hurts the CNN (−3.3; −4.3 to −2.1). The Kalman filters see a zero run as a legitimate measurement of zero, which is a plausible reason they cannot help; we did not test this.

**Overall.** Of 156 paired comparisons, 61 are significant (36 help, 25 hurt), and the sign of an effect depends on the corruption, severity and model.

### 5.2 Is signal quality a proxy for recognition accuracy?

Across the 36 (model, corruption, severity) conditions, the filter with the highest SNR was also the most accurate in only 13. The median Spearman correlation between SNR and accuracy across filters is 0.65. Choosing the highest-SNR filter costs 0.42 points on average relative to the best filter (worst case 3.2 points). In 2 of 144 cells, a filter raised SNR by more than 0.5 dB and lowered accuracy by more than 0.5 points. SNR is therefore a decent guide to the sign of an effect but an imperfect guide to which filter is best, so the hypothesis that better signal quality does not always give better recognition is only weakly supported.

![Figure 4](../assets/fig_snr_vs_accuracy.png)
*Figure 4: signal SNR versus accuracy per model, corruption and preprocessing step.*

### 5.3 Kalman filtering on CNN features

All variants use the same 1D-CNN and are evaluated on stream-level corruption, paired against the plain CNN (V0): clean 90.1, noise 72.3, drift 49.1, missing 84.3 and spikes 84.2%.

**Table 2: change versus the plain CNN at the severe level (points; * = 95% interval excludes 0)**

| Variant | Clean | Noise | Drift | Missing | Spikes |
|---|---|---|---|---|---|
| V1 signal Kalman, fixed | +0.2 | +1.6 | −0.8 | −0.4 | −0.2 |
| V1 signal Kalman, adaptive | +0.2 | −2.5* | −1.2* | +1.4* | +4.4* |
| V2 pre-pool plug-in, fixed | 0.0 | −0.1* | −0.1 | 0.0 | 0.0 |
| V2 pre-pool plug-in, adaptive | 0.0 | −0.1* | −0.1* | 0.0 | 0.0 |
| V2 pre-pool trained, fixed | +0.5 | +7.1* | +3.8* | +0.8 | +3.1* |
| V2 pre-pool trained, adaptive | +0.2 | −2.1 | +0.6 | +0.8 | −0.9 |
| V3 post-pool plug-in, fixed | −0.4* | −0.2 | +2.0* | +0.6* | −0.4* |
| V3 post-pool plug-in, adaptive | 0.0 | 0.0 | +1.3* | +0.8* | 0.0 |
| V3 post-pool trained, fixed | +1.1* | +4.6* | +10.2* | +3.0* | +5.1* |
| V3 post-pool trained, adaptive | +1.1* | +6.3* | +11.1* | +3.9* | +5.7* |

![Figure 5](../assets/fig_kf_delta_heatmap.png)
*Figure 5: change versus the plain CNN for every feature-space variant, condition and severity level (points; stars mark intervals that exclude zero).*

**The proposal's ordering is not supported.** We hypothesised that filtering before pooling would beat filtering after pooling. The data show the opposite.

- *Pre-pool plug-in is inert* (changes of at most 0.1 point everywhere). After two pooling stages the feature map has only 32 time steps and is already smooth, so little remains to filter. A diagnostic during development showed that the stage is active (it changes up to 3% of predictions) but that the changes do not affect accuracy.
- *Pre-pool trained is unreliable.* The fixed-gain version gains +7.1 points on noise, but the adaptive version loses 2.1 on noise and 0.9 on spikes. In the earlier run (Section 5.6) the fixed-gain version gave −0.5 on noise. Because the sign changes between runs, we do not consider the effect of this variant established.
- *Post-pool trained helps everything.* Both gains are significant on every corruption, with the largest effect on drift (+10.2 and +11.1), the corruption that every signal-level filter failed on. It also adds about +1.1 on clean data.

**It is not generic temporal smoothing.** We smoothed the same clean-trained CNN across consecutive windows without a Kalman filter and without training (Section 3.5). These controls change accuracy by only −1.0 to +2.5 points (for example, EMA of probabilities: +0.6 noise, +0.95 drift, +0.55 spikes, +1.3 missing). The trained adaptive post-pool filter beats each control by +2.9 to +4.1 points on noise, +8.1 to +9.6 on drift, +4.2 to +5.5 on spikes and +1.9 to +2.9 on missing samples, with every interval excluding zero. On clean data the differences against the EMA controls are not significant. The post-pool plug-in, by contrast, does no better than the controls (−2.2 to −3.4 on noise). This shows that the benefit comes from training the network with the filter in the loop, not from smoothing its outputs afterwards.

*Confound.* The trained post-pool model also trains on sequences of 16 consecutive windows, while the controls and the baseline never see sequences, so "Kalman filter" and "training on sequences" are not separated. A partial handle is available: replacing the adaptive gain by a fixed gain (a constant-gain temporal filter) reduces the gain by 1.7 (noise), 0.9 (drift), 0.9 (missing) and 0.6 (spikes), which is the part attributable to adaptivity.

**Signal-level and post-pool filtering are complementary.** Signal-level adaptive Kalman wins on spikes (+4.4) and missing samples (+1.4) but loses on noise (−2.5) and drift (−1.2); the trained adaptive post-pool filter gains on all four. A limitation of the post-pool idea is that it assumes the activity persists; activities change about every 11 windows, and in a development diagnostic with heavy smoothing, accuracy fell to 27% because the filter smeared across the changes.

### 5.4 Corruption-aware training

Training on random corruptions (Section 3.5) changes the picture.

**Table 3: corruption-aware training, accuracy (%)**

| Model | Clean | Noise | Drift | Spikes | Missing |
|---|---|---|---|---|---|
| CNN, clean-trained (V0) | 90.1 | 72.3 | 49.1 | 84.2 | 84.3 |
| CNN, corruption-trained | 91.4 | 87.9 | 78.1 | 90.6 | 89.0 |
| Signal-level adaptive Kalman | 91.1 | 88.3 | 76.4 | 90.8 | 89.2 |
| Pre-pool trained, fixed | 91.7 | 87.8 | 78.6 | 91.0 | 88.8 |
| Pre-pool trained, adaptive | 90.9 | 85.5 | 77.8 | 89.8 | 89.0 |
| Post-pool trained, fixed | 90.5 | 88.8 | 78.3 | 89.5 | 90.0 |
| Post-pool trained, adaptive | 90.2 | 87.8 | 79.7 | 89.5 | 88.6 |

Corruption-aware training improves the plain CNN by +15.6 points on noise (95% CI 13.3 to 18.3), +29.0 on drift (26.0 to 31.9), +6.4 on spikes and +4.8 on missing samples; clean accuracy changes by +1.3 (not significant). Against this stronger baseline, no Kalman variant helps robustly. The only significant differences are post-pool adaptive on drift (+1.5; 0.9 to 2.3), signal-level adaptive on drift (−1.7) and pre-pool adaptive on noise (−2.4). Most of the earlier feature-Kalman gain is therefore recovered by training the plain CNN on corruptions. Corruption-aware training does not rescue the pre-pool adaptive variant either (noise −2.4), so its failure is not simply caused by clean-only training. The training corruptions are from the same family as the test corruptions, so this experiment shows that training exposure explains most of the gain, not that the models are robust to unseen corruption types.

### 5.5 Comparison with published results

**Table 4: UCI-HAR, official 21/9 subject split (pooled test accuracy)**

| Method | Accuracy (%) | Setting |
|---|---|---|
| SVM, 561 features, Anguita et al. [9] | 96.0 | published; features from median and 20 Hz Butterworth-filtered signals |
| LSTM-CNN, Xia et al. [11] | 95.78 | published; 22 training subjects, **not** the official split; window 128, step 64 |
| 1D convnet, Ronao and Cho [10] | 94.79 | published, raw sensor data (95.75 with added FFT information); split not confirmed from the full text |
| RBF SVM, 561 official features (ours) | 95.62 | official split; GroupKFold by subject for hyper-parameters |
| Random Forest, ~160 features (ours) | 93.50 | 5 seeds, SD 0.19 |
| CNN-LSTM (ours) | 92.77 | 5 seeds |
| 1D-CNN (ours) | 91.27 | mean of 5 seeds; one seed collapsed to 84.56%, the other four are 92.6 to 93.4% (median 92.64%) |

For our models, we trained on all 21 training subjects with the epoch count taken from the matching validation run, and tested on the 2,947 official test windows. The subject-averaged accuracies (the headline metric elsewhere in this report) are CNN 90.7, CNN-LSTM 92.1, Random Forest 93.2 and SVM 95.3.

*Fairness.* Published numbers are pooled window-level accuracies from single runs with their own protocols. Xia et al. use a different split, so their number is not directly comparable. Anguita et al.'s SVM uses engineered features that include gravity/body separation, jerk and magnitude signals, which our Random Forest features do not. Our deep models are small, trained for at most 30 epochs with a fixed configuration and not tuned to reach published accuracy. The 561-feature SVM benchmark reproduces the published 96% within 0.4 points, which shows that our data handling and evaluation pipeline is sound. We attribute the 2 to 4 point gap of our deep models to training budget and tuning but did not test this, and we note the large variation across seeds for the CNN.

### 5.6 How stable are these results? (sensitivity to tuning)

An earlier run of the same code (a different GPU, with its own validation tuning) selected different parameters: adaptive Kalman (Q, α) = (0.2, 1.0) instead of (2.0, 0.5), fixed R = 0.5 instead of 0.1, wavelet level 2 instead of 1. The candidates differ in validation score by 0.5 to 2 points, which is the size of the tuning noise itself (six validation subjects, one network per candidate), so the tuner cannot separate them.

| Claim | Earlier run | Final run | Stable? |
|---|---|---|---|
| Low-pass helps noise (RF, severe) | +23.3 | +23.1 | yes |
| No step fixes drift | yes | yes | yes |
| Adaptive Kalman helps spikes | +2.7 | +1.9 | yes (mean over models, levels) |
| Adaptive Kalman on noise (mean) | +9.2 | +1.3 | **no** |
| Wavelet on noise (mean) | +10.7 | +3.0 | **no** |
| Pre-pool plug-in is inert | yes | yes | yes |
| Post-pool trained helps all corruptions | +2.5 to +8.0 | +3.0 to +11.1 | yes |
| Post-pool trained beats the controls | yes | yes | yes |
| Pre-pool trained, fixed, noise | −0.5 | +7.1 | **no (sign flips)** |

Conclusions about the low-pass filter, drift, spikes, the inert pre-pool plug-in, post-pool training and the controls are stable. Conclusions about which signal-level filter wins on noise, and about the pre-pool trained variant, depend on the tuned smoothing strength and on run-to-run variation, and should be read as such.

### 5.7 Summary of the hypotheses

- **H1 (pre-pool beats post-pool):** not supported; the opposite holds (Section 5.3).
- **H2 (the effect depends on corruption type, severity and model):** supported (Section 5.1; the sign of an effect flips across corruptions for the same step).
- **H3 (better signal quality does not always mean better recognition):** weakly supported (Section 5.2).
- **H4 (adaptive beats fixed when errors vary):** supported for spikes only (adaptive minus fixed: spikes +1.1, drift +0.4, noise −0.4, missing −0.5, averaged over models and severities).

---

## 6. Discussion

**Match the tool to the corruption.** The most useful result is a simple map. A low-pass filter handles broadband noise, an outlier-rejecting Kalman gate handles spikes, and nothing in our three families handles drift or missing samples. Choosing a filter by SNR improvement alone would often pick a good filter but not always the best one.

**Model matters.** The Random Forest is far more fragile than the neural models to noise (22.0% against 72.6 and 69.5% unfiltered), because its features are statistics that noise inflates directly, and therefore benefits most from preprocessing. The neural models are more robust by themselves, so filtering adds less.

**Kalman filtering belongs after pooling, trained, and is partly a temporal-context effect.** A Kalman layer on pooled features across consecutive windows, trained end to end, improved all four corruptions and beat training-free smoothing. We cannot separate the filter from the sequence training, so the claim we can make is that a trained temporal filter on pooled features helps; the claim that the Kalman structure is essential is not supported. The pre-pool placement that the proposal favoured does not help: by the time features are pooled the time axis is short and smooth.

**Training exposure explains most of the gain.** Corruption-aware training of the plain CNN closed most of the gap, and the Kalman variants then added little. For a practitioner who can anticipate the corruption, training with it is simpler and about as effective as any of the filters. Filtering and Kalman layers are most useful when training with corruption is impossible, and this experiment does not test that case.

**Limitations.**
- Corruptions are synthetic stress tests. UCI-HAR is distributed already filtered, so the results do not establish robustness to real sensor failure rates.
- Butterworth and wavelet filtering are offline and zero-phase, while the Kalman filters are causal, so the comparison favours the offline filters in timing realism terms.
- Nine test subjects give wide intervals, and six validation subjects make tuning noisy (Section 5.6).
- The post-pool filter assumes that the activity persists across windows and uses earlier windows of the same wearer.
- One dataset, one corruption model per type, and a corruption-aware training family that overlaps the test family.
- Our deep models are 2 to 4 points below published results, and the CNN shows high variance across seeds in the final fit.
- The comparison with the literature is limited by differences in split, metric and features (Section 5.5).

---

## 7. Conclusion

Whether cleaning the signal helps wearable activity recognition depends on the match between the filter and the corruption, and on the model. A 12 Hz low-pass filter reliably helps against noise, an adaptive Kalman filter reliably helps against spikes, and none of the three preprocessing families helps against drift or missing samples; the benefit of Kalman and wavelet filtering on noise depends on tuning that our validation protocol cannot pin down. Moving the Kalman filter inside the network works after pooling, across consecutive windows, when trained end to end (up to +11.1 points on drift), and beats training-free smoothing, but not before pooling. However, training a plain CNN on random corruptions recovers most of the gain, and against that baseline the Kalman variants add little. Future work should test corruption types outside the training family, real sensor failures, a high-pass or detrending step for drift, a matched sequence-trained baseline to separate the Kalman structure from temporal context, and more subjects for validation and testing.

---

## References

[1] R. E. Kalman, "A new approach to linear filtering and prediction problems," *Journal of Basic Engineering*, vol. 82, no. 1, pp. 35–45, 1960.
[2] S. Butterworth, "On the theory of filter amplifiers," *Experimental Wireless and the Wireless Engineer*, vol. 7, pp. 536–541, 1930.
[3] D. L. Donoho and I. M. Johnstone, "Ideal spatial adaptation by wavelet shrinkage," *Biometrika*, vol. 81, no. 3, pp. 425–455, 1994.
[4] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
[5] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.
[6] R. G. Krishnan, U. Shalit and D. Sontag, "Deep Kalman filters," arXiv:1511.05121, 2015.
[7] G. Revach et al., "KalmanNet: Neural network aided Kalman filtering for partially known dynamics," *IEEE Transactions on Signal Processing*, 2022. arXiv:2107.10043.
[8] C. Xie, Y. Wu, L. van der Maaten, A. Yuille and K. He, "Feature denoising for improving adversarial robustness," in *CVPR*, 2019. arXiv:1812.03411.
[9] D. Anguita, A. Ghio, L. Oneto, X. Parra and J. L. Reyes-Ortiz, "A public domain dataset for human activity recognition using smartphones," in *ESANN*, 2013.
[10] C. A. Ronao and S.-B. Cho, "Human activity recognition with smartphone sensors using deep learning neural networks," *Expert Systems with Applications*, vol. 59, pp. 235–244, 2016. doi:10.1016/j.eswa.2016.04.032.
[11] K. Xia, J. Huang and H. Wang, "LSTM-CNN architecture for human activity recognition," *IEEE Access*, vol. 8, pp. 56855–56866, 2020. doi:10.1109/ACCESS.2020.2982225.
[12] F. J. Ordóñez and D. Roggen, "Deep convolutional and LSTM recurrent neural networks for multimodal wearable activity recognition," *Sensors*, vol. 16, no. 1, art. 115, 2016.
[13] "When de-noising hurts: A systematic study of speech enhancement effects on modern medical ASR systems," arXiv:2512.17562, 2025.
[14] M. Stathatos, B. Hobley, P. Perona and S. Marks, "SAVeD: Learning to denoise low-SNR video for improved downstream performance," arXiv:2504.00161, 2025.
[15] "Task-oriented low-dose CT image denoising," in *MICCAI*, 2021.
[16] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *NeurIPS*, 2019.
[17] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
[18] G. R. Lee, R. Gommers, F. Wasilewski, K. Wohlfahrt and A. O'Leary, "PyWavelets: A Python package for wavelet analysis," *Journal of Open Source Software*, vol. 4, no. 36, art. 1237, 2019.
[19] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *ICLR*, 2015.

(Reference formatting is provisional and will be converted to the required template. Items [8], [13], [14] and [15] should have their author lists re-checked against the source before submission.)

---

## Appendix A: Reproducibility

All code is public at https://github.com/masud1901/wearable-har-fault-robustness. `python run_all.py` downloads UCI-HAR, tunes preprocessing, runs every experiment and analysis, and writes a results bundle (CSV, figures, tables, logs, and no model files). The Colab notebook in the repository runs the same pipeline on a GPU and ends with one download. The run reported here used commit `b01ba45` on a Tesla T4. A `--quick` mode runs a reduced version of every stage in minutes.
