# Kalman Filtering for Robust Wearable Activity Recognition: Signal Space vs. Feature Space

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/masud1901/kalman-har-robustness/blob/main/notebooks/colab_reproduce.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)

Official code for a controlled study of **when preprocessing and Kalman filtering help wearable human activity
recognition (HAR) under sensor corruption**, and of a new placement of the filter: **inside the network, on CNN
features**, instead of on the raw signal.

<p align="center"><img src="assets/fig_accuracy_vs_severity.png" width="92%"><br>
<em>Accuracy vs. corruption severity for every preprocessing step and model (5 seeds; shaded bands are 95% bootstrap intervals over test subjects).</em></p>

## Abstract

Wearable inertial sensors suffer from noise, baseline drift, spikes and missing samples, and it is common practice
to clean the signal before classification. We ask when that actually helps. On UCI-HAR with strictly subject-wise
evaluation, we cross three preprocessing steps (Butterworth low-pass, Kalman filtering with fixed and
blind-adaptive gain, wavelet denoising) with three recognisers (Random Forest on hand-crafted features, 1D-CNN,
CNN-LSTM) under four synthetic corruption types at three severities, without ever telling a model the severity.
We further study Kalman filtering of CNN **features**, before pooling (along time inside a window) and after pooling
(across consecutive windows), as plug-in filters on a trained network and as layers trained end to end, and we add
training-free temporal-smoothing controls and corruption-aware training to attribute the effects. Reconstruction
quality is reported but not treated as a proxy for task performance.

## Key findings

Numbers are subject-averaged accuracy on the 9 official test subjects, mean of 5 seeds, severe corruption level unless noted;
"points" are percentage points; intervals are 95% bootstrap over subjects.

1. **Preprocessing helps only where its assumption matches the corruption.** A 12 Hz Butterworth low-pass is the most reliable
   fix for Gaussian noise (Random Forest 22.0% to 45.1%, +23 points; CNN +3.8, CNN-LSTM +5.3). Adaptive Kalman filtering is the best
   step for spikes (+8.7 RF, +3.8 CNN, +4.7 CNN-LSTM). No step helps with baseline drift or missing samples, and wavelet and
   Butterworth lower CNN accuracy under drift (-2.9 and -2.4).
2. **Signal-level Kalman results depend on tuning.** Re-tuning on validation subjects chose weaker smoothing and cut the Kalman gain on
   noise from +9 to +1 points averaged over models; near-tied candidates cannot be separated with six validation subjects. The
   low-pass, drift and spike conclusions did not change (see [Sensitivity](#sensitivity-to-preprocessing-tuning)).
3. **Kalman filtering of CNN features: filtering after pooling works, before pooling does not.** A plug-in filter before pooling is inert
   (|change| <= 0.1 point). A Kalman layer across consecutive windows, trained end to end, improves all four corruptions
   (adaptive: +6.3 noise, +11.1 drift, +5.7 spikes, +3.9 missing) and beats training-free smoothers (EMA, moving average) by 2-10 points.
   Caveat: it also trains on window sequences that those controls do not see.
4. **Corruption-aware training removes most of the benefit.** A plain CNN trained on random corruptions gains +15.6 (noise) and +29.0
   (drift) points over the clean-trained CNN; no Kalman variant then improves on it by a robust margin (only post-pool adaptive on drift, +1.5).
5. **Pipeline check against published results.** An RBF SVM on the official 561 features reaches 95.6% (Anguita et al.: 96%). Our
   deep models reach 91.3% (CNN, median 92.6%), 92.8% (CNN-LSTM) and 93.5% (Random Forest on ~160 features), 2-4 points below published deep models.

## Repository structure

```
kalmanhar/            package: data, stream corruption, preprocessing, models, Kalman layers, metrics
experiments/          one entry point per experiment (tuning, grid, feature-space Kalman, controls, ...)
analysis/             aggregation, bootstrap CIs, paired tests, figures, LaTeX tables, summary
configs/              preprocessing hyper-parameters chosen on validation subjects
scripts/              dataset download
notebooks/            Colab notebook: the whole study in one run
run_all.py            one-go driver: data -> experiments -> analysis -> results_bundle.zip
tests/                unit tests
```

## Setup

```bash
git clone https://github.com/masud1901/kalman-har-robustness.git && cd kalman-har-robustness
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py            # UCI-HAR (CC BY 4.0), ~60 MB, verified 7,352 / 2,947 windows
python -m pytest tests -q
```

## Reproducing the results

**One command** (about 2-3 h on a single T4 GPU; each stage is resumable):

```bash
python run_all.py            # writes results/ and results_bundle.zip (CSV, figures, tables, logs; no models)
python run_all.py --quick    # ~10 min smoke test of every stage
```

or open the Colab notebook (badge above), choose a GPU runtime and run all cells; it ends with one zip download.

Output is streamed live: each line is prefixed with the task that printed it (`[grid_s0] ... epoch 10/30 val_acc=...`),
`>> START` / `<< DONE` mark tasks with a progress count, and a heartbeat every minute lists what is running, its last
output line and a rough ETA (`--quiet` keeps only task starts/finishes and heartbeats). Full logs: `results/logs/`.

| Item | Command | Output (under `results/`) |
|---|---|---|
| Preprocessing tuning (validation subjects only) | `python -m experiments.tune_preprocess` | `tuned_params.json` |
| Main grid: 5 preprocessing x 3 models x 13 conditions x 5 seeds | `python -m experiments.run_grid` then `python -m analysis.analyze_grid` | `analysis/aggregate.csv`, `paired_vs_none.csv`, `table_severe_accuracy.*`, `fig_*` |
| Feature-space Kalman (pre-pool / post-pool, plug-in / end-to-end) | `python -m experiments.run_feature_kalman` then `python -m analysis.analyze_feature_kalman` | `analysis_feature_kalman/` |
| Temporal-smoothing controls | `python -m experiments.run_control` then `python -m analysis.analyze_control` | `analysis_feature_kalman/control_*.csv` |
| Corruption-aware training | `python -m experiments.run_noiseaware` then `python -m analysis.analyze_noiseaware` | `analysis_feature_kalman/noiseaware_*.csv` |
| Literature comparison (final fit + 561-feature SVM) | `python -m experiments.run_literature` then `python -m analysis.analyze_literature` | `analysis/table_literature.*` |
| All key numbers | `python -m analysis.summary` | `results_summary.md` |

## Method in brief

**Data and protocol.** UCI-HAR raw inertial signals (9 channels, 128 samples, 50 Hz, 6 activities). The official
subject-disjoint test subjects are kept as test; training subjects are split into train/validation per seed;
normalisation uses training subjects only. Metrics are accuracy and macro-F1 averaged over test subjects, with 95%
bootstrap intervals over subjects and paired comparisons against no preprocessing. Five seeds.

**Corruptions** (synthetic stress tests; severity is never given to any model): Gaussian noise (15/5/0 dB), baseline
drift (0.25/0.75/1.5), spikes (rate/magnitude), and missing samples (5/15/30% of a window, zero-filled, no mask).

**Preprocessing**: Butterworth low-pass; random-walk Kalman filter with a fixed gain or with a blind per-window noise
estimate and innovation gating; wavelet soft-thresholding. All parameters are tuned on validation subjects only.

**Models**: Random Forest on about 160 hand-crafted time/frequency features, 1D-CNN, CNN-LSTM.

**Feature-space Kalman**: a Kalman stage on CNN features, either along time on the pre-pool feature map, or across
consecutive windows on the pooled vector (reset only at subject boundaries, never on labels). For these experiments
corruption is applied to the stitched continuous stream, so overlapping windows share the same noise.

## Results

Everything below is generated by `python -m analysis.summary` (`results_summary.md` in the bundle). The numbers come from one
run on a Colab T4 GPU (commit `b01ba45`).

<p align="center"><img src="assets/fig_delta_heatmap.png" width="92%"><br>
<em>Paired change in accuracy vs. no preprocessing (points); * marks intervals that exclude 0.</em></p>

<p align="center"><img src="assets/fig_kf_delta_heatmap.png" width="92%"><br>
<em>Feature-space Kalman variants vs. the plain CNN (V1 signal, V2 pre-pool, V3 post-pool; plug-in and end-to-end).</em></p>

**Accuracy (%) at the severe level (subject-averaged, mean of 5 seeds)**

| Model | Prep. | Clean | Noise | Drift | Spikes | Missing |
|---|---|---|---|---|---|---|
| RF | none | 91.1 | 22.0 | 39.2 | 74.9 | 88.3 |
| RF | Butterworth | 91.1 | **45.1** | 39.3 | 83.3 | 88.6 |
| RF | Kalman adaptive | 91.3 | 27.7 | 39.3 | **83.6** | 88.3 |
| CNN | none | 90.7 | 72.6 | 49.7 | 85.6 | 87.2 |
| CNN | Butterworth | 89.8 | **76.3** | 47.2 | 86.2 | 84.0 |
| CNN | Kalman adaptive | 90.2 | 73.7 | 49.6 | **89.5** | 86.1 |
| CNN-LSTM | none | 89.7 | 69.5 | 47.9 | 83.8 | 84.6 |
| CNN-LSTM | Butterworth | 89.9 | **74.8** | 47.8 | 86.8 | 86.6 |
| CNN-LSTM | Kalman adaptive | 89.6 | 72.3 | 47.5 | **88.5** | 84.9 |

Full table (all five preprocessing options, with intervals): `analysis/table_severe_accuracy.*` in the bundle.

**Comparison with published results (UCI-HAR official 21/9 subject split, pooled test accuracy)**

| Method | Accuracy (%) | Note |
|---|---|---|
| SVM, 561 features, Anguita et al. 2013 | 96.0 | published |
| LSTM-CNN, Xia et al. 2020 | 95.78 | published; 22 training subjects, not the official split |
| 1D convnet, Ronao & Cho 2016 | 94.79 | published (95.75 with FFT features) |
| RBF SVM, 561 features (ours) | 95.62 | reproduces the classical benchmark |
| Random Forest, ~160 features (ours) | 93.50 | 5 seeds |
| CNN-LSTM (ours) | 92.77 | 5 seeds |
| 1D-CNN (ours) | 91.27 | mean of 5 seeds; one seed collapsed to 84.6%, the other four are 92.6-93.4 |

Published numbers come from single runs with their own protocols; our deep models are trained with a small fixed budget and are not tuned to close this gap.

### Sensitivity to preprocessing tuning

An earlier run of the same code (different GPU, re-tuned preprocessing parameters) selected stronger Kalman and wavelet smoothing. Under those
parameters adaptive Kalman and wavelet gave +9 and +11 points on noise (averaged over models and levels) instead of +1.3 and +3.0, while Butterworth
(+6.1 vs +5.2), the drift and spike results, the inert pre-pool plug-in, and the post-pool results were unchanged in sign. The pre-pool end-to-end variant
changed sign (fixed gain: -0.5 vs +7.1 on noise). We therefore treat the Kalman-on-signal numbers as depending on tuning, and the post-pool and low-pass conclusions as stable.

## Limitations

- Corruptions are **synthetic**. UCI-HAR is distributed already filtered, so the results do not establish robustness
  to raw sensor failure rates.
- The post-pool filter uses earlier windows of the same subject and exploits that neighbouring windows usually share
  an activity; the controls in this repo separate generic temporal smoothing from the Kalman filter.
- Filtering baselines are offline (zero-phase Butterworth, wavelet); the Kalman filters are causal.
- Only one dataset (UCI-HAR) and one corruption model per type.
- Published UCI-HAR numbers use different splits and metrics in places; `table_literature.*` lists the differences.

## Citation

```bibtex
@software{masud2026kalmanhar,
  author = {Masud, Md Akmol},
  title  = {Kalman filtering for robust wearable activity recognition: signal space vs. feature space},
  year   = {2026},
  url    = {https://github.com/masud1901/kalman-har-robustness}
}
```

## Acknowledgments and data

UCI-HAR: D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, *A Public Domain Dataset for Human Activity
Recognition Using Smartphones*, ESANN 2013 (CC BY 4.0, <https://archive.ics.uci.edu/dataset/240>).

## License

MIT, see [LICENSE](LICENSE).
