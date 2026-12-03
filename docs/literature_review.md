# Literature review

> This review covers the **original filtering study**. It does not cover the later stress-test work; see
> `literature_breakdown.md` and `research_statement.md`.

Scope: sensor-based human activity recognition (HAR) with inertial data, robustness to sensor corruption, preprocessing and Kalman filtering, temporal smoothing, small models, and the evaluation protocols that make numbers comparable. Most claims below were checked against the paper's own page (abstract, results table or full text); the one item whose split could not be confirmed from the available text is noted in the table. The table at the end lists the quantitative claims used for positioning, with their source and the setting each applies to. Where a source is a preprint or software release, that is stated. Bibliographic entries are in `literature.bib`.

## 1. HAR from smartphone and wearable inertial sensors

Smartphone HAR was put on a common benchmark by the UCI-HAR dataset: 30 volunteers, six activities, 2.56 s windows of 128 samples at 50 Hz with 50% overlap, a subject-disjoint 21/9 train/test split and 561 hand-crafted features [anguita2013]. The authors report 96% accuracy with a one-vs-all SVM with a Gaussian kernel on features computed from median- and low-pass-filtered signals. Deep models replaced hand-crafted features: a 1D convolutional network on raw signals reports 94.79% on the same test set (95.75% with added FFT information) [ronao2016]; an LSTM followed by convolutions reports 95.78% but with a different split (22 training subjects) [xia2020]; and the DeepConvLSTM family combines convolutional feature extractors with recurrent layers for multimodal wearable data [ordonez2016]. A survey of deep HAR organises the open problems into feature extraction, annotation scarcity, distribution discrepancy across users, time and sensors, resource-constrained deployment, and the noise that "sensory data inevitably includes" [chen2021survey]. The last two, robustness to sensor noise and small models for wearable devices, are the ones this project studies.

Three further datasets are used here because they differ from UCI-HAR in sensors, sampling rate and number of subjects: MotionSense (24 subjects, six activities, an iPhone 6s in the trouser pocket, 50 Hz) [malekzadeh2019]; WISDM v1.1 (phone accelerometer, six activities; the original paper describes 29 users, the released raw file contains 36 user ids) [kwapisz2011]; and PAMAP2 (nine subjects, three IMUs, 100 Hz, 12 protocol activities) [reiss2012].

## 2. Evaluation protocol decides what numbers mean

Samples from one wearer are not independent, and overlapping windows make neighbours nearly identical. Random k-fold cross-validation therefore leaks information between training and test windows. Dehghani et al. measured the effect and report that k-fold cross-validation overestimates performance by about 10% (16% with overlapping windows) relative to subject-wise cross-validation, and that overlapping windows bring no gain under subject-wise validation [dehghani2019]. Bragança et al. reach the same conclusion for mobile HAR systems and recommend validation by subject or group when the model must serve new users [braganca2022]. Consequence for this project: all of our evaluation is subject-wise with the test subjects fixed per dataset, and published accuracies obtained with other protocols are listed as context with their settings, never as a like-for-like comparison.

## 3. Small models for wearables

A line of work designs HAR networks for edge devices. TinyHAR (ISWC 2022, best paper) uses per-channel convolutions, a cross-channel transformer encoder, one LSTM layer and temporal attention, and reports that it is several times smaller than DeepConvLSTM while often matching or exceeding it [zhou2022tinyhar]. TinierHAR combines residual depthwise-separable convolutions, GRUs and temporal aggregation, evaluated on 14 datasets, with 2.7x fewer parameters than TinyHAR and 43.3x fewer than DeepConvLSTM at the same average F1 [bian2025tinierhar]. Two 2026 preprints push further: mu-Bi-ConvLSTM reaches 11.4K parameters on average (about 93.4% macro-F1 on UCI-HAR) [mandal2026microbi], and BabyMamba-HAR uses selective state-space models with about 27K parameters and an 86.5% average macro-F1 over eight benchmarks, comparable to TinyHAR [mandal2026babymamba]. The consistent message is that 10-60K-parameter models stay competitive, with accuracy varying a lot by dataset (macro-F1 around 93-97 on UCI-HAR, about 92 on MotionSense, 77-83 on WISDM and 66-74 on PAMAP2 in the preprint that re-runs three of these models on all datasets [mandal2026microbi]). This is the size regime we use (about 15-25K parameters), and it makes full multi-dataset, multi-seed experiments feasible on a single GPU.

## 4. Preprocessing and robustness to sensor corruption

The three classical preprocessing families are low-pass filtering (the Butterworth filter [butterworth1930]), Kalman filtering [kalman1960] and wavelet shrinkage [donoho1994]. Each embeds an assumption about the signal or the noise. Evidence that such cleaning helps HAR is mixed. Mohammed and Tashev found that large motion artifacts (SNR down to -12 dB) cut the F1-score of a state-of-the-art HAR model by up to 77%, and that a learned representation (a deconvolutional sequence-to-sequence autoencoder) raised SNR from -12 dB to +18.2 dB and F1 by 55.3% for locomotion, whereas for locomotion a vanilla Kalman filter "often performs worse than noisy data itself" [mohammed2017]. Learned cleaning with corruption-aware training is the other route: Centaur trains a convolutional denoising autoencoder with a stochastic corruption process (noise and consecutive missing data) in front of an attention-based classifier and is 10.89-16.56% more accurate than two robust fusion baselines under missing data [xaviar2024centaur]; MCSTN simulates five failure modes plus noise, conditions the model on a missingness mask and needs under one million parameters [fan2026mcstn]; a wavelet-infused multilevel network reports robustness to noise and missing sensors, and notes that on UCI-HAR and PAMAP2 performance decreased slightly after adding noise at high SNR [liu2024wavelet]. Augmentation is a cheaper form of the same idea (about 3% F1 improvement on the WEAR challenge with jitter, scaling, MixUp and CutMix) [salunkhe2024]. Outside HAR, "denoise first" is also questioned: speech enhancement degraded recognition in all 40 tested configurations for four modern ASR systems [chondhekar2025]; task-oriented denoising argues denoisers should be trained with the downstream task [zhang2021ct]; SAVeD denoises low-SNR video with downstream performance in mind [stathatos2026saved]; and feature denoising blocks inside a network improve adversarial robustness [xie2019]. Our questions follow from this: which corruption does which step fix, and is cleaning in signal space better or worse than corruption-aware training and than filtering inside the network?

## 5. Kalman filtering combined with learned models

Deep Kalman Filters put a state-space structure around neural networks for sequential data [krishnan2015]. KalmanNet keeps the Kalman recursion but computes the gain with a recurrent network, which retains the interpretability of the filter while learning model mismatch from data [revach2022]. For classification, the categorical Kalman filter (CatKF) models class probabilities with a softmax whose parameters evolve as a dynamic linear model, evaluated on PAMAP2, DSA and USC-HAD with leave-one-subject-out validation: it matches an MLP and is beaten only by Random Forest and XGBoost, and its adaptive-gain variant underperformed the fixed one, which the authors attribute to an inaccurate approximation in the adaptive update and to near-zero gains when the model is highly confident [pitombeira2026catkf]. Bayram's classification filtering fuses class-probability streams from several classifiers with a state-space model and demonstrates it on IMU activity data [bayram2025]. These works motivate two of our placements, a Kalman stage on the network's embedding and a Kalman stage with the network's inference as the measurement, and the CatKF result is a direct precedent for our finding that adaptive gain is not uniformly better than fixed gain.

## 6. Temporal smoothing of recognizer outputs

Consecutive windows usually share an activity, and the simplest way to use that is to smooth outputs over time. Suutala et al. combine SVM class probabilities with an HMM-type transition matrix and Viterbi decoding; accuracy rose from 90.65% (SVM) to 93.58% on 17 activities [suutala2007]. On the CAPTURE-24 free-living data, adding an HMM on top of base models "consistently achieves big improvements" and Random Forest + HMM is competitive with the costlier models without it [chan2024capture24]. Hence the non-Kalman competitors in our search are a causal EMA, a moving average and an online HMM filter, not only an unfiltered network.

## 7. Gaps and positioning

1. **No systematic map of filter versus corruption type across datasets.** Existing robust-HAR work proposes one architecture and tests it on a mix of corruptions [xaviar2024centaur, fan2026mcstn]. We cross three classical preprocessing steps with three recognizers, four corruption types and three severities, on four datasets, with subject-bootstrap intervals and paired comparisons, and without ever giving the model the severity.
2. **Where should a Kalman filter act in a network?** Kalman-with-learning work mostly replaces the filter's model or gain [krishnan2015, revach2022] or makes the filter the classifier [pitombeira2026catkf]. We compare signal-space, pre-pool feature, post-pool feature and logit-space placement of a simple Kalman recursion against EMA, moving-average and HMM controls and against corruption-aware training. Feature-space placements are tested as plug-in filters and as layers trained end to end; the logit-space Kalman is a training-free post-hoc stage.
3. **Small models.** Most robustness studies use models of 100K to several million parameters; we ask the same questions of 15-25K-parameter recognizers, which is the deployment regime of [zhou2022tinyhar, bian2025tinierhar, mandal2026microbi].
4. **Fair comparison.** Published accuracies depend on the split [dehghani2019, braganca2022]; every comparison with the literature in this project states the split and metric differences.

## Claim table (claim, source, setting)

| Claim | Source | Setting |
|---|---|---|
| UCI-HAR: 30 subjects, 6 activities, 561 features, 21/9 split, SVM 96% | anguita2013 | features from median + 20 Hz Butterworth filtered signals; official split |
| 94.79% (95.75% with FFT) with a 1D convnet | ronao2016 | raw signals; split details not stated in the abstract |
| 95.78% LSTM-CNN (95.80% in the results section) | xia2020 | 22 training subjects, not the official split |
| k-fold CV overestimates by ~10% (16% with overlapping windows); overlap no gain under subject CV | dehghani2019 | their own HAR experiments with KNN/DT/NB/NCC |
| TinyHAR several times smaller than DeepConvLSTM, often matches or exceeds | zhou2022tinyhar | ISWC 2022 short paper, best paper award |
| TinierHAR 2.7x fewer params than TinyHAR, 43.3x fewer than DeepConvLSTM; 14 datasets | bian2025tinierhar | their protocol |
| mu-Bi-ConvLSTM 11.4K params; UCI-HAR 93.41 macro-F1; table of DeepConvLSTM/TinyHAR/TinierHAR per dataset (UCI 93.61/96.53/96.37; MotionSense 91.64/92.67/91.99; WISDM 81.25/77.09/83.06; PAMAP2 66.20/73.22/74.07) | mandal2026microbi | arXiv preprint, their splits |
| BabyMamba-HAR ~27K params, 86.52% average macro-F1 over 8 benchmarks | mandal2026babymamba | arXiv preprint |
| Kalman filter often worse than noisy data for locomotion; DSTSAE SNR -12 to +18.2 dB, F1 +55.3% (locomotion) | mohammed2017 | free-mode body sensor network data |
| Centaur 10.89-16.56% higher accuracy than two robust fusion baselines under missing data | xaviar2024centaur | five IMU datasets, stochastic corruption training |
| MCSTN: five failure modes + noise, mask-aware, < 1M params | fan2026mcstn | arXiv preprint; PAMAP2, Opportunity, WISDM |
| On UCI-HAR and PAMAP2 performance decreased slightly after adding noise at high SNR | liu2024wavelet | arXiv preprint |
| Augmentation: ~3% F1 improvement | salunkhe2024 | WEAR challenge |
| Speech enhancement degraded ASR in 40/40 configurations | chondhekar2025 | arXiv preprint; medical speech, MetricGAN+ only |
| CatKF matches MLP, beaten by RF and XGBoost; adaptive variant worse than fixed | pitombeira2026catkf | PAMAP2, DSA, USC-HAD, LOSO |
| KalmanNet: RNN-computed Kalman gain | revach2022 | state estimation, not HAR |
| DTS: SVM 90.65% to 93.58% (17 activities) with HMM-type smoothing | suutala2007 | 13 subjects, 4 accelerometers |
| HMM on top of base models consistently improves; RF+HMM competitive | chan2024capture24 | CAPTURE-24, wrist accelerometer, free living |

## 8. Stress-test study (added 2026-12-02)

Related work for `report/paper_stress/`. Entries are in `report/paper_stress/references.bib`. Read as abstracts, search
results or metadata only, except where Sections 4 and 7 above already checked them. Read each before submitting.

| Source | What is used | Relation to our study |
|---|---|---|
| mohammed2017 | motion artefacts cut F1 strongly; vanilla Kalman filter often worse than noisy data | faults matter; filtering is not automatic |
| xaviar2024centaur, fan2026mcstn, liu2024wavelet, hamadameen2026 | defences for noisy or missing sensor data | they propose defences; we locate collapse |
| um2017, iwana2021, salunkhe2024 | augmentation | our augmented regime |
| turdalyuly2026 | cross-dataset benchmark with synthetic perturbations; no calibration drift or intermittent failures | closest recent benchmark: read it in full |
| banos2014, stisen2015, tang2026 | placement, device and handling shift | context for PAMAP2 subject 108 |
| hendrycks2019, mintun2021 | graded corruption benchmarks | design precedent |
| tian2021, benz2021, medi2024 | class-wise robustness differs (images) | class behaviour is not a new idea |
| hein2019 | ReLU networks confident far from training data | context for confident collapse |

Not found in this limited search: a time-series **classification** study comparing deep networks and a Random Forest at
dense severities and reporting which class predictions collapse into. This is not evidence of novelty.

