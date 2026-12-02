## 1. Introduction

### 1.1 Motivation

Human activity recognition (HAR) from smartphone and wearable inertial sensors is used in health monitoring, fitness tracking and context-aware interaction. Real sensors are imperfect: they add noise, drift slowly, produce outliers and drop samples [chen2021survey]. A standard response is to clean the signal before classification with a low-pass filter, a wavelet denoiser or a Kalman filter. The assumption is that a cleaner signal gives a better classifier, but that is not guaranteed. A filter removes information as well as noise, each filter encodes an assumption about the noise, and modern networks can learn to ignore some corruption by themselves. Evidence from other domains shows that denoising can fail to help or even hurt downstream recognition [chondhekar2025, zhang2021ct, stathatos2026saved], and in HAR a plain Kalman filter has been reported to do worse than the noisy signal for locomotion [mohammed2017].

Two practical facts shape the problem. First, wearables have tight compute budgets, so recognisers of 10 to 60 thousand parameters are increasingly used [zhou2022tinyhar, bian2025tinierhar, mandal2026microbi]. Second, activities persist over many consecutive windows, so a recogniser's outputs or features can be filtered over time, which is exactly what a Kalman filter does. This suggests using the Kalman filter not only on the raw signal but inside the recogniser, with the network's own inference or representation as the measurement.

### 1.2 Problem statement

We study four research questions.

1. **RQ1 (preprocessing).** For which corruption types and severities does each of three preprocessing steps (Butterworth low-pass, Kalman filtering of the raw signal, wavelet denoising) improve a recogniser, and for which recognisers?
2. **RQ2 (placement of the Kalman filter).** If the Kalman measurement is the network's representation or inference rather than the raw signal, where should it act: before pooling (along time inside a window), after pooling (across consecutive windows), or on the output logits? Is a trained filter better than a plug-in filter?
3. **RQ3 (best robust pipeline).** Among all combinations of small backbones, Kalman stages and training regimes, what is the best pipeline when selected on validation subjects only, and does the best Kalman-based pipeline beat the best pipeline that uses no Kalman filter (EMA, moving average, HMM, corruption-aware training)?
4. **RQ4 (generality).** Do the answers hold across datasets with different sensors, sampling rates and numbers of subjects, and for networks small enough for wearables?

We keep four hypotheses from the project proposal: **H1** filtering features before pooling works better than filtering only the pooled representation; **H2** the effect of filtering depends on corruption type, severity and model; **H3** better signal quality does not always mean better recognition; **H4** an adaptive filter is more useful than a fixed one when sensor errors vary.

### 1.3 Contributions

- A controlled, multi-dataset evaluation (UCI-HAR, MotionSense, WISDM, PAMAP2) of three preprocessing steps and a no-filter baseline across three recognisers, four corruption types and three severities, with subject-wise evaluation, seeds, subject-bootstrap intervals and paired comparisons. The severity of a corruption is never given to a model, and every criterion is reported on every dataset.
- Kalman filtering placed in signal space, in feature space before and after pooling, and in logit space, both as a plug-in on a trained network and as a layer trained end to end, for networks with about 10 to 25 thousand parameters.
- Attribution controls: training-free temporal smoothing (EMA, moving average, online HMM) of the same network and corruption-aware training of the baseline, to separate the Kalman filter from temporal context and from training on damaged data.
- A validation-only search for the best robust pipeline over three backbones (small CNN, CNN-LSTM, tiny Transformer), Kalman and non-Kalman temporal stages and two training regimes, with the best Kalman and non-Kalman candidates compared on held-out subjects.
- A literature review that is checked against the sources, a comparison with published UCI-HAR results with the setting differences stated, and public code that regenerates every number in one run.

---

## 2. Literature Review and Background

### 2.1 HAR on smartphone and wearable inertial data

UCI-HAR [anguita2013] put smartphone HAR on a common benchmark: 30 volunteers, six activities, 2.56 s windows (128 samples at 50 Hz) with 50% overlap, a subject-disjoint 21/9 split and 561 hand-crafted features. The authors report 96% accuracy for a one-vs-all SVM with a Gaussian kernel on features computed from median- and Butterworth-filtered signals. Deep models replaced hand-crafted features: a 1D convolutional network on raw signals reports 94.79% on the same test set, and 95.75% with added FFT information [ronao2016]; an LSTM followed by convolutions reports 95.78% but trains on 22 subjects instead of the official 21 [xia2020]; DeepConvLSTM combines convolutional feature extractors with recurrent layers for multimodal wearable data [ordonez2016]. A survey of deep HAR groups the open problems into feature extraction, annotation scarcity, distribution discrepancy across users, time and sensors, deployment on constrained devices, and the noise that sensory data inevitably contains [chen2021survey]. The last two, noise and small models, are the subject of this report.

We also use MotionSense (24 subjects, six activities, an iPhone in the trouser pocket, 50 Hz) [malekzadeh2019], WISDM v1.1 (phone accelerometer, six activities) [kwapisz2011] and PAMAP2 (nine subjects, three IMUs, 100 Hz) [reiss2012]. They differ from UCI-HAR in sensors, sampling rate, channels and number of subjects.

### 2.2 Evaluation protocol determines what a number means

Samples from one wearer are not independent, and overlapping windows make neighbours nearly identical. Random k-fold cross-validation therefore leaks information between training and test windows: it overestimates performance by about 10% (16% with overlapping windows) compared with subject-wise validation, and overlapping windows bring no gain under subject-wise validation [dehghani2019]. Subject-wise validation is also recommended whenever a model must serve new users [braganca2022]. All of our evaluation is subject-wise with fixed test subjects per dataset, and published accuracies obtained with other protocols are context, not like-for-like comparisons.

### 2.3 Small models for wearables

TinyHAR uses per-channel convolutions, a cross-channel transformer encoder, one LSTM layer and temporal attention, and is several times smaller than DeepConvLSTM while often matching or exceeding it [zhou2022tinyhar]. TinierHAR combines residual depthwise-separable convolutions, GRUs and temporal aggregation, with 2.7 times fewer parameters than TinyHAR and 43.3 times fewer than DeepConvLSTM at the same average F1 over 14 datasets [bian2025tinierhar]. Two 2026 preprints go further: $\mu$Bi-ConvLSTM reaches 11.4K parameters [mandal2026microbi] and BabyMamba-HAR about 27K parameters with selective state-space models [mandal2026babymamba]. In the preprint that re-runs DeepConvLSTM, TinyHAR and TinierHAR on all four of our datasets, macro-F1 is about 93 to 97 on UCI-HAR, 92 on MotionSense, 77 to 83 on WISDM and 66 to 74 on PAMAP2 [mandal2026microbi]. We therefore use models of about 10 to 25K parameters.

### 2.4 Preprocessing and robustness to sensor corruption

Low-pass filtering [butterworth1930], Kalman filtering [kalman1960] and wavelet shrinkage [donoho1994] are the classical preprocessing families, and each rests on an assumption about the noise. The evidence that cleaning helps HAR is mixed. Mohammed and Tashev report that motion artifacts at an SNR of $-12$ dB cut the F1-score of a state-of-the-art HAR model by up to 77%, that a learned representation raised SNR from $-12$ to $+18.2$ dB and locomotion F1 by 55.3%, and that a vanilla Kalman filter for locomotion "often performs worse than noisy data itself" [mohammed2017]. Learned cleaning with corruption-aware training is the other route: Centaur trains a convolutional denoising autoencoder with a stochastic corruption process in front of an attention-based classifier and is 10.89 to 16.56% more accurate than two robust fusion baselines under missing data [xaviar2024centaur]; MCSTN simulates five failure modes and noise, conditions on a missingness mask, and needs under one million parameters [fan2026mcstn]; a wavelet-infused multilevel network reports robustness to noise and missing sensors, with a slight decrease on UCI-HAR and PAMAP2 when high-SNR noise was added [liu2024wavelet]. Augmentation is a cheaper form of the same idea [salunkhe2024]. Outside HAR the same question appears: speech enhancement degraded four modern ASR systems in all 40 tested configurations [chondhekar2025], and task-oriented denoising argues that denoisers should be trained for the downstream task [zhang2021ct, stathatos2026saved]. Feature denoising blocks inside a network improve adversarial robustness [xie2019], which motivates filtering features rather than inputs.

### 2.5 Kalman filtering combined with learned models

Deep Kalman Filters place a state-space structure around neural networks for sequences [krishnan2015]. KalmanNet keeps the Kalman recursion but computes the gain with a recurrent network [revach2022]. For classification, the categorical Kalman filter models class probabilities with a softmax whose parameters evolve as a dynamic linear model; on PAMAP2, DSA and USC-HAD with leave-one-subject-out validation it matches an MLP and is beaten only by Random Forest and XGBoost, and its adaptive-gain variant is weaker than the fixed one [pitombeira2026catkf]. Classification filtering fuses class-probability streams from several classifiers with a state-space model and demonstrates it on IMU data [bayram2025]. These works motivate two of our placements, a Kalman stage on the network's embedding and one with the network's inference as the measurement, and the categorical Kalman filter result is a precedent for asking whether adaptive gain really beats fixed gain (H4).

### 2.6 Temporal smoothing of recogniser outputs

Consecutive windows usually share an activity, and the simplest way to use that is to smooth the recogniser's outputs. Combining SVM class probabilities with an HMM-type transition matrix and Viterbi decoding raised accuracy from 90.65% to 93.58% on 17 activities [suutala2007]; on CAPTURE-24, an HMM on top of base models consistently improves them, and Random Forest with an HMM is competitive with costlier models without one [chan2024capture24]. Our non-Kalman competitors are therefore a causal EMA, a causal moving average and an online HMM filter, in addition to corruption-aware training.

### 2.7 Positioning

Existing robust-HAR work proposes one architecture and tests it on a mix of corruptions [xaviar2024centaur, fan2026mcstn]; Kalman-with-learning work mostly changes the filter's model or gain [krishnan2015, revach2022] or makes the filter the classifier [pitombeira2026catkf]. We (i) map which classical step fixes which corruption across three recognisers and four datasets, (ii) compare four placements of a simple Kalman recursion in a small network against temporal-smoothing and corruption-aware-training controls, (iii) search for the best robust pipeline with selection on validation subjects only, and (iv) state the split and metric differences in every comparison with published numbers.

---

## 3. Methodology

### 3.1 Overview

Each window of raw inertial signals is corrupted, optionally preprocessed by one of three steps, and classified by one of three recognisers. Preprocessing uses only the corrupted window: never the clean signal, a label, a mask of missing samples or the severity. Models are trained on preprocessed clean training data and tested on preprocessed corrupted test data (the matched protocol: the same step is applied at training and test time). The feature-space and best-pipeline experiments add temporal stages across consecutive windows of one wearer.

### 3.2 Preprocessing (three steps and a baseline)

1. **Butterworth low-pass.** A fourth-order zero-phase low-pass filter along time; the cutoff (in Hz, clipped below Nyquist) is chosen on validation subjects.
2. **Kalman filter on the raw signal.** A per-channel random-walk model with process variance $Q$ and measurement variance $R$:
   P⁻ = P + Q, K = P⁻ / (P⁻ + R), x_t = x_{t-1} + K (z_t − x_{t-1}), P = (1 − K) P⁻.
   - *Fixed:* one global $(Q, R)$.
   - *Adaptive:* $R$ is estimated per window and channel from the observed signal only, as (α σ̂)² where σ̂ is the median absolute deviation of first differences divided by 0.6745√2 (exact for white noise); measurements whose normalised innovation exceeds 4 are skipped ($K = 0$), so isolated outliers are discarded instead of smoothed into their neighbours.
3. **Wavelet denoising.** Soft thresholding of the detail coefficients of a Daubechies-4 decomposition, with the noise scale estimated blindly from the finest band and the universal threshold scaled by a tuned factor.

The baseline applies no preprocessing.

### 3.3 Recognisers (small)

- **Random Forest** (300 trees) on about 160 hand-crafted features computed from the corrupted, preprocessed window: per-channel mean, standard deviation, minimum, maximum, MAD, interquartile range, energy, skewness, kurtosis, mean-crossing rate, dominant frequency, band energies, spectral entropy, plus per-triplet magnitude area and inter-axis correlations.
- **Small 1D-CNN** (20K parameters for 9 channels): a convolution stem, three depthwise-separable blocks with two max-pooling stages, global average pooling and a linear head.
- **Small CNN-LSTM** (22K): the same stem followed by one LSTM layer whose last state feeds a linear head.
- **Tiny Transformer** (22K, best-pipeline search only): the stem followed by one self-attention encoder block over time and mean pooling.

All networks expose the same tap points: a feature map $(F, T')$ after the stem (pre-pool) and a pooled embedding of dimension $F$ (post-pool). Training uses Adam, at most 15 epochs, validation-subject early selection, with tensors resident on the GPU.

### 3.4 Kalman filtering inside the recogniser

A random-walk Kalman recursion is inserted at three places, shown with the signal-level reference in Figure 1.

- **Pre-pool (V2).** The filter runs along the $T'$ time steps of the feature map inside one window.
- **Post-pool (V3).** The filter runs on the pooled embedding across consecutive windows of one wearer's stream, reset only at wearer boundaries and never on labels.
- **Logit-space (L).** The network's inference is the measurement: a Kalman filter on the logits with $R_t = r\,(0.25 + H_t/\log K)$, where $H_t$ is the entropy of the softmax. An uncertain prediction is a noisier measurement, so the gain decides how far the state follows the current prediction. $(Q, r)$ is chosen on validation subjects.

The feature-space formulation is scale-free: in the fixed mode $R = 1$; in the adaptive mode $R = \alpha\, r^2/\bar r^2$, where $r^2$ is the window's own squared mean absolute first difference along time and $\bar r^2$ is a reference computed from clean training windows only. $Q$ is learned per channel (and $\alpha$ in the adaptive mode). Each variant is evaluated as a **plug-in** on a network trained without it and as a layer **trained end to end** (post-pool variants are trained on sequences of consecutive windows). V1 is the CNN on a Kalman-filtered signal.

![Figure 1](../assets/fig_kalman_placements.png)
*Figure 1: where the Kalman filter acts. V1 filters the raw signal; V2 filters the feature map along time before pooling; V3 filters the pooled vectors across consecutive windows of one wearer. Orange boxes are Kalman stages.*

### 3.5 Controls

- **Training-free temporal stages** on the logits of the same network: a causal EMA of probabilities, a causal moving average, and an online HMM filter whose transition matrix is estimated from the training label sequence and whose emissions are probabilities divided by the class prior. Strength parameters are chosen on validation subjects. If these match a Kalman stage, the gain is generic temporal smoothing.
- **Corruption-aware training.** The network and the Kalman variants are retrained on randomly corrupted data: each epoch, every stitched run of consecutive windows is corrupted with a random type and severity (20% of runs clean), without telling the model. Selection uses the mean of clean and corrupted validation accuracy. The training family overlaps the test family, so this is robust training with known corruption types, not generalisation to unseen ones.

### 3.6 Best-pipeline search and selection protocol

A candidate is a triple (backbone, training regime, stage) with backbone in {CNN, CNN-LSTM, Transformer}, training in {clean, corruption-aware} and stage in {none, signal Kalman, trained post-pool Kalman layer, EMA, moving average, HMM, logit Kalman}. Each gets a validation score (the mean of clean and mixed-corruption accuracy on validation subjects). The selected pipeline is the candidate with the highest validation score; the best Kalman-family candidate (signal Kalman, post-pool Kalman layer, logit Kalman) and the best non-Kalman candidate are likewise chosen on validation only and then compared on the test subjects. Test subjects never influence a choice.

---

## 4. Experimental Setup

### 4.1 Datasets and protocol

| Dataset | Subjects | Windows | Channels | Rate / window | Classes | Test subjects |
|---|---|---|---|---|---|---|
| UCI-HAR | 30 | 10,299 | 9 (body acc, gyro, total acc) | 50 Hz / 128 | 6 | 9 (official split) |
| MotionSense | 24 | 21,539 | 9 (user acc, rotation rate, gravity) | 50 Hz / 128 | 6 | 8 |
| WISDM v1.1 | 36 | 32,925 | 3 (accelerometer) | 20 Hz / 64 | 6 | 12 |
| PAMAP2 | 9 | 15,023 | 18 (acc and gyro of hand, chest, ankle) | 100 to 50 Hz / 128 | 12 | 3 |

Windows overlap by 50% inside continuous, label-pure recordings. Evaluation is strictly subject-wise: the test subjects are fixed for each dataset (UCI-HAR's official 9; for the others every third subject in sorted order), validation subjects are drawn per seed from the rest (20% of all subjects), and channel normalisation uses the training subjects only. PAMAP2 has only nine subjects, so its training set has four and its test set three subjects; its intervals are wide.

### 4.2 Corruptions

Each type is applied at three severities to the standardised signal (units are standard deviations of the normalised signal). Severity is never given to any model.

| Type | Mild | Moderate | Severe |
|---|---|---|---|
| Gaussian noise (SNR) | 15 dB | 5 dB | 0 dB |
| Baseline drift (sinusoid amplitude; 0.2 to 1.2 cycles per window, random phase) | 0.25 | 0.75 | 1.5 |
| Spikes (rate per sample, magnitude std) | 0.002, 2 | 0.01, 3 | 0.03, 4 |
| Missing samples (fraction of window lost per channel, zero-filled, no mask) | 5% | 15% | 30% |

The random generator depends only on (seed, condition), so every method sees the identical corrupted test set and comparisons are paired. For the main grid corruption is applied per window; for the feature-space, control and best-pipeline experiments consecutive overlapping windows are stitched back into continuous runs from raw samples only, corrupted once and re-windowed, so overlapping windows share the corruption as they would on a real sensor.

### 4.3 Experimental design

- **Main grid (RQ1, H2, H3, H4):** 5 preprocessing options (none, Butterworth, Kalman fixed, Kalman adaptive, wavelet) × 3 recognisers × 13 conditions (clean and 4 types × 3 severities).
- **Feature-space Kalman (RQ2, H1):** 11 variants (V0 plain CNN; V1 signal fixed/adaptive; V2 and V3 each plug-in/trained × fixed/adaptive) × 13 conditions, plus the temporal-smoothing controls and corruption-aware retraining.
- **Best-pipeline search (RQ3):** 3 backbones × 2 training regimes × 7 stages (42 candidates) × 13 conditions.
- **Literature comparison (UCI-HAR):** a final fit on all 21 training subjects (epochs from the matching validation run) tested on the 2,947 official test windows, plus an RBF SVM on the 561 official features as a pipeline check.
- **Seeds:** five on UCI-HAR and three on each other dataset; seeds change the validation split, initialisation and training order.

### 4.4 Hyper-parameter selection

Preprocessing parameters are chosen per dataset on validation subjects with a small CNN per candidate, scoring the mean of clean validation accuracy and accuracy on a mid-severity mixture of the four corruptions. Grids: Butterworth cutoff at 12, 20, 32, 48 and 64% of Nyquist; fixed Kalman $Q \in \{0.2, 0.5, 2\}$ × $R \in \{0.1, 0.5, 2\}$; adaptive Kalman $Q \in \{0.2, 0.5, 2\}$ × $\alpha \in \{0.25, 0.5, 1\}$; wavelet level {1, 2} × threshold scale {0.5, 1, 1.5}. Temporal-stage strengths (EMA weight, moving-average length, HMM emission temperature, logit-Kalman $(Q, r)$) are chosen on validation subjects. No test data informs any choice.

### 4.5 Metrics, criteria and statistics

The headline metric is **subject-averaged accuracy** (accuracy per test subject, averaged; macro-F1 is reported alongside). Intervals are 95% bootstrap intervals over test subjects. Paired effects are mean differences against the matched baseline on the same subjects, corruptions and seeds; a difference is significant when its interval excludes zero. On every dataset we report these **criteria**: clean accuracy and macro-F1; mean accuracy over the 12 corruption conditions; worst-condition accuracy; worst-subject accuracy; parameters; multiply-accumulates per window; CPU latency per window; training time; paired deltas; and the average rank across datasets. For the literature comparison we also report pooled window-level accuracy, the metric of the published papers.

### 4.6 Implementation

Python, PyTorch, scikit-learn, NumPy/SciPy and PyWavelets [paszke2019, pedregosa2011, lee2019]; Adam [kingma2015]. All experiments run in one automated pipeline on a Google Colab GPU; every number in this report comes from that run (Section 5.8 reports an earlier UCI-HAR run with larger networks as a sensitivity check).
