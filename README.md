# Kalman Filtering for Robust Wearable Activity Recognition: Signal Space vs. Feature Space

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/masud1901/kalman-har-robustness/blob/main/notebooks/colab_reproduce.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)

Official code for a controlled study of **when preprocessing and Kalman filtering help wearable human activity
recognition (HAR) under sensor corruption**, and of a new placement of the filter: **inside the network, on CNN
features**, instead of on the raw signal.

<p align="center"><img src="assets/fig_accuracy_vs_severity.png" width="92%"><br>
<em>Accuracy vs. corruption severity for every preprocessing step and model (placeholder until the final run is published).</em></p>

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

> Filled from the final run: see [`results_summary.md`](#results) and the tables below.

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

Generated by `python -m analysis.summary` into `results_summary.md`.

<!-- RESULTS -->
_To be filled from the final run._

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
