# Kalman Filtering for Robust Wearable Activity Recognition: Signal Space vs. Feature Space

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/masud1901/kalman-har-robustness/blob/main/notebooks/colab_reproduce.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)

Official code for a controlled study of **when preprocessing and Kalman filtering help wearable human activity
recognition (HAR) under sensor corruption**, and of a new placement of the filter: **inside the network, on CNN
features**, instead of on the raw signal.

> **Status (25 November 2026).** The code supports all four datasets, but the results committed in this README are the
> completed **UCI-HAR small-network** run (Kaggle phase A, commit `e090241`, 5 seeds). MotionSense, WISDM and PAMAP2
> results are not yet included. A protocol revision is in progress: stream-level corruption and preprocessing, a causal
> stream-level signal Kalman, 3-fold subject-wise cross-validation on PAMAP2, per-dataset/per-fold tuned parameters, and
> hierarchical bootstrap with false-discovery-rate control. See [Protocol status](#protocol-status). The earlier
> large-network UCI run is preserved in git history (commit `b01ba45`).

<p align="center"><img src="assets/fig_accuracy_vs_severity.png" width="92%"><br>
<em>UCI-HAR, small networks: accuracy vs. corruption severity for every preprocessing step and model (5 seeds; shaded bands are 95% bootstrap intervals over test subjects).</em></p>

## Abstract

Wearable inertial sensors suffer from noise, baseline drift, spikes and missing samples, and it is common practice
to clean the signal before classification. We ask when that actually helps, and what the best robust pipeline is when
Kalman filters are one of the available tools. On four datasets (UCI-HAR, MotionSense, WISDM, PAMAP2) with strictly
subject-wise evaluation, we cross three preprocessing steps (Butterworth low-pass, Kalman filtering with fixed and
blind-adaptive gain, wavelet denoising) with three recognisers (Random Forest on hand-crafted features, a small
1D-CNN, a small CNN-LSTM; the networks have about 15-25K parameters) under four synthetic corruption types at three
severities, without ever telling a model the severity. We further study Kalman filtering of CNN **features** (before
pooling along time, after pooling across consecutive windows) as plug-in filters on a trained network and as layers
trained end to end, and of the network's **logits** as a training-free post-hoc filter.
Training-free temporal smoothers (EMA, moving average, online HMM)
and corruption-aware training are the controls. Finally, a validation-only search over backbones (including a tiny
Transformer), Kalman stages and training regimes picks the best robust pipeline and compares it with the best
non-Kalman pipeline. Every criterion (accuracy, robustness, worst case, cost) is reported by the analysis for every
dataset that has been run. The results committed here are UCI-HAR only; the code and commands support all four
datasets.

## Key findings (UCI-HAR, small networks, 20-23K parameters)

The numbers below are from the completed small-network UCI-HAR run on a Kaggle Tesla T4 (commit `e090241`, 5 seeds).
They are subject-averaged accuracy on the 9 official test subjects, severe corruption level unless noted; "points" are
percentage points; intervals are 95% bootstrap over subjects.

1. **Preprocessing helps only where its assumption matches the corruption.** A 5 Hz Butterworth low-pass is the best
   fix for Gaussian noise at 0 dB: Random Forest 22.0% to 59.6% (+37.6 points, CI [+33.5, +41.3]), 1D-CNN 56.8% to
   83.0% (+26.3, CI [+22.3, +30.2]), CNN-LSTM 50.1% to 79.4% (+29.3, CI [+27.0, +31.8]). Wavelet is a close second on
   noise (+36.2, +18.9, +22.3) but does essentially nothing for spikes (+0.8, 0.0, +1.5). No step improves baseline
   drift by more than 1.6 points or missing samples by more than one point, and the Kalman filters hurt drift for RF
   and CNN at the severe level (CNN adaptive: -4.8, CI [-5.3, -4.2]).
2. **Adaptive Kalman is the strongest Kalman variant and the best spike filter for RF and CNN; fixed gain trades noise
   for missing samples.** Adaptive Kalman gives +14.8 RF, +17.4 CNN and +22.9 CNN-LSTM points on spikes (fixed gain:
   +9.9, +15.8, +18.8) and +34.8/+21.8/+21.0 on noise. Butterworth is comparable on spikes and slightly better for
   CNN-LSTM (+23.6 vs +22.9). Pooled over models and severities (H4), adaptive minus fixed is +0.63 on noise, +0.46 on
   drift, +1.03 on spikes and -0.92 on missing samples.
3. **Feature-space Kalman is unstable at this scale, not a general win.** The pre-pool plug-in is inert (mean
   |change| <= 0.15 point, maximum 0.29 over the 12 corrupted conditions); the post-pool plug-in is also small on
   average (mean |change| 0.41-0.53), but reaches +1.6 on drift and +1.0 to +1.2 on missing samples at the severe
   level. Trained end to end, the pre-pool fixed-gain variant helps
   severe noise (+5.3), drift (+2.3) and spikes (+1.2) but is only +0.37 on average over the 12 corrupted conditions;
   the adaptive pre-pool variant averages -2.43. The post-pool trained variants average -2.84 (fixed) and -2.14
   (adaptive), with severe spikes at -9.6/-10.1 and noise at -4.6/-3.7. The trained post-pool layer is 5-8 points worse
   than an EMA of the same features on noise and spikes. H1 (post-pool beats pre-pool when both are trained) is not
   supported: pre-pool minus post-pool is +1.46 points.
4. **Corruption-aware training dominates every Kalman variant.** A plain CNN trained on random corruptions gains +33.9
   (noise), +26.3 (drift), +14.5 (spikes) and +0.9 (missing) points over the clean-trained CNN. No Kalman variant then
   improves on it by a significant margin on noise, spikes or missing samples; on drift, post-pool layers help
   (+4.5 adaptive, +5.1 fixed; 81.8% and 82.4% vs 77.3%). Adding Kalman filtering to an already corruption-aware model
   is not a robust win.
5. **The validation-selected best pipeline contains no Kalman filter.** Of 42 candidates (3 backbones x 7 stages x
   {clean, corruption-aware}), the best validation score goes to a tiny Transformer with corruption-aware training and
   an online HMM across windows (`transformer|aug|hmm`, 92.67; clean 91.4, mean corrupted 90.6, worst condition 84.9).
   The best Kalman-family candidate (CNN + augmentation + Kalman on logits) scores 92.04 on validation, 0.63 points
   behind the selected candidate; on test it is 0.63 points behind averaged over the corrupted conditions
   (CI [-1.53, +0.56], not significant) and 1.78 points behind on drift (CI [-2.95, -0.31], significant). Caveat:
   the runner-up `cnn|aug|hmm` is 0.10 validation points behind but better on test (clean 92.4, mean corrupted 91.6,
   worst condition 86.0), so "HMM on top wins" is not a strong conclusion.
6. **Pipeline check against published results.** An RBF SVM on the official 561 features reaches 95.62% (Anguita et
   al.: 96%). Our small neural networks reach 93.20% (1D-CNN, subject mean 92.62; pooled SD 1.02) and 91.70% (CNN-LSTM,
   subject mean 90.90; pooled SD 0.78); a Random Forest on about 156 features reaches 93.50%. The neural models are 1-4
   points below the published deep models with roughly an order of magnitude fewer parameters.

## Repository structure

```
kalmanhar/            package: datasets, stream corruption, preprocessing, small models, Kalman layers, temporal stages, metrics
experiments/          one entry point per experiment (tuning, grid, feature-space Kalman, controls, best-pipeline search, ...)
analysis/             aggregation, bootstrap CIs, paired tests, figures, LaTeX tables, cross-dataset summary, summary
configs/              UCI-HAR seed-0 tuned parameters; per-dataset tuning is written to results/<dataset>/tuned_params.json
scripts/              dataset download and merge_results.py (combine Kaggle phase bundles)
docs/                 literature review (with a claim-and-source table) and its BibTeX file
kaggle/               Kaggle runner (run_kaggle.py) and Kaggle-specific notes
notebooks/            Colab notebook (full study) and Kaggle notebook (phased run)
assets/               figures embedded in this README
run_all.py            one-go driver: data -> experiments -> analysis -> results_bundle.zip
tests/                unit tests
```

## Setup

```bash
git clone https://github.com/masud1901/kalman-har-robustness.git && cd kalman-har-robustness
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py            # UCI-HAR, MotionSense, WISDM, PAMAP2 (~800 MB compressed; ~2.9 GB extracted for PAMAP2)
python -m pytest tests -q
```

The dataset-dependent tests require the downloaded data; run the download step first.

## Reproducing the results

**One command** (all four datasets, small networks; each stage is resumable):

```bash
python run_all.py                       # writes results/<dataset>/, results/cross_dataset/ and results_bundle.zip (no models)
python run_all.py --quick               # ~15 min smoke test of every stage on all datasets
python run_all.py --datasets uci_har    # one dataset only
```

The `--size full` option (the original larger networks) is not supported end to end: the best-pipeline search requires
the small models and exits when `KALMANHAR_SIZE != "small"`.

On a **Kaggle** GPU kernel, use [`kaggle/README.md`](kaggle/README.md) and
[`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb): the driver takes a wall-clock budget and
runs one dataset group per session, which keeps each phase inside Kaggle's 12 h cap.

```bash
python kaggle/run_kaggle.py --datasets uci_har --budget-min 600 \
    --data-dir /kaggle/working/data --out-dir /kaggle/working/out \
    --zip /kaggle/working/results_bundle.zip

# combine phase bundles from separate Kaggle sessions, then regenerate all analyses
python scripts/merge_results.py --zips results_bundle_*.zip --dest results --analyse
```

Output is streamed live: each line is prefixed with the task that printed it (`[wisdm_grid_s0] ... epoch 10/15 val_acc=...`),
`>> START` / `<< DONE` mark tasks with a progress count, and a heartbeat every minute lists what is running, its last
output line and a rough ETA (`--quiet` keeps only task starts/finishes and heartbeats). Full logs: `results/logs/`.

| Item | Command (set `KALMANHAR_DATASET=<name>` or use `run_all.py`) | Output (under `results/<dataset>/`) |
|---|---|---|
| Preprocessing tuning (validation subjects only) | `python -m experiments.tune_preprocess` | `tuned_params.json` |
| Main grid: 5 preprocessing x 3 models x 13 conditions | `python -m experiments.run_grid` then `python -m analysis.analyze_grid` | `analysis/aggregate.csv`, `paired_vs_none.csv`, `table_severe_accuracy.*`, `fig_*` |
| Feature-space Kalman (pre-pool / post-pool, plug-in / end-to-end) | `python -m experiments.run_feature_kalman` then `python -m analysis.analyze_feature_kalman` | `analysis_feature_kalman/` |
| Temporal-smoothing controls | `python -m experiments.run_control` then `python -m analysis.analyze_control` | `analysis_feature_kalman/control_*.csv` |
| Corruption-aware training | `python -m experiments.run_noiseaware` then `python -m analysis.analyze_noiseaware` | `analysis_feature_kalman/noiseaware_*.csv` |
| Best-pipeline search (backbones x Kalman/HMM/EMA stages x clean/aug) | `python -m experiments.run_best` then `python -m analysis.analyze_best` | `analysis_best/criteria_table.csv`, `best_vs_nonkalman.csv`, `fig_best_candidates.png` |
| Literature comparison, UCI-HAR (final fit + 561-feature SVM) | `python -m experiments.run_literature` then `python -m analysis.analyze_literature` | `analysis/table_literature.*` |
| Per-dataset key numbers | `python -m analysis.summary` | `results_summary.md` |
| All datasets: criteria, hypotheses H1-H4, average ranks | `python -m analysis.cross_dataset --results-root results` | `results/cross_dataset/` |
| Kaggle phase run | `python kaggle/run_kaggle.py ...` (see `kaggle/README.md`) | `results_bundle.zip` |
| Merge phase bundles | `python scripts/merge_results.py --zips results_bundle_*.zip --dest results --analyse` | merged `results/` tree |

`--skip-tune` reuses `results/<dataset>/tuned_params.json` when it exists. If it does not, `cfg.load_tuned` falls back
to the single UCI-HAR-tuned `configs/tuned_params.json`; that fallback is unsafe for MotionSense, WISDM and PAMAP2.
Tune per dataset or merge per-dataset results before using `--skip-tune`.

## Protocol status

The numbers in this README and the planned next run use different protocols. Read the current numbers as the
UCI-HAR result under the mixed protocol described below, not the final multi-dataset result.

| Aspect | Current committed results (UCI-HAR) | Planned next run |
|---|---|---|
| Corruption | main grid: window-level (`data.corrupt`); feature/control/noise-aware/best: stream-level (`stream.corrupt_stream_*`) | all families: stream-level |
| Preprocessing | signal-level steps applied per window with state reset; the post-pool Kalman already spans windows | signal-level steps applied per recording; Kalman state carried across windows |
| PAMAP2 split | fixed every-third test (3 test / 2 validation / 4 training) | 3-fold subject-wise CV (3 test / 1 validation / 5 training per fold) |
| Tuned parameters | one UCI set; `--skip-tune` can fall back to it for every dataset | per-dataset, per-fold configs; a missing config is an error |
| Statistics | subject bootstrap; no multiplicity correction | nested subject x seed bootstrap; Benjamini-Hochberg FDR |
| Datasets | UCI-HAR | UCI-HAR, MotionSense, WISDM, PAMAP2 |

## Method in brief

**Datasets and protocol.** UCI-HAR (30 subjects, 9 channels, 128-sample windows at 50 Hz), MotionSense (24 subjects, 9 channels, 50 Hz),
WISDM v1.1 (36 users, accelerometer only, 20 Hz, 64-sample windows) and PAMAP2 (9 subjects, hand/chest/ankle IMUs = 18 channels,
resampled to 50 Hz). Windows overlap by 50%. Test subjects are fixed per dataset (UCI-HAR: the official split; others: every third
subject); validation subjects are drawn per seed; normalisation uses training subjects only. Metrics are accuracy and macro-F1 averaged
over test subjects, with 95% bootstrap intervals over subjects and paired comparisons against no preprocessing. Five seeds on UCI-HAR, three on the others.

<p align="center"><img src="assets/fig_kalman_placements.png" width="88%"><br>
<em>The four Kalman placements: 1 signal (S-KF), 2 pre-pool feature map (Pre-KF), 3 pooled embedding across windows (Post-KF), 4 logits across windows (Logit-KF).</em></p>

**Corruptions** (synthetic stress tests; severity is never given to any model): Gaussian noise (15/5/0 dB), baseline
drift (0.25/0.75/1.5), spikes (rate/magnitude), and missing samples (5/15/30% of a window, zero-filled, no mask). The
grid has 13 conditions: clean plus four corruption types at three severities.

**Preprocessing**: Butterworth low-pass; random-walk Kalman filter with a fixed gain or with a blind per-window noise
estimate and innovation gating; wavelet soft-thresholding. All parameters are tuned per dataset on validation subjects
only. In the committed UCI-HAR run the filters are applied per window; the planned rerun stitches the continuous
recording and filters it once (see [Protocol status](#protocol-status)).

**Models** (small, about 15-25K parameters): Random Forest on hand-crafted time/frequency features (about 156 for
UCI-HAR, 52 for WISDM, 312 for PAMAP2); a depthwise-separable 1D-CNN; a CNN-LSTM; in the best-pipeline search also a
tiny Transformer encoder.

**Feature-space and logit-space Kalman**: a Kalman stage on CNN features, either along time on the pre-pool feature map,
or across consecutive windows on the pooled vector (reset only at subject boundaries, never on labels); or a Kalman
filter on the logits with the network's inference as the measurement and its entropy as measurement noise. Corruption
is applied to the stitched continuous stream in the feature-space, control, noise-aware and best-pipeline experiments,
so overlapping windows share the same noise. The main grid in the current committed run uses window-level corruption;
the rerun unifies it with the stream-level protocol.

**Best-pipeline search**: every candidate (backbone x {none, signal Kalman, trained post-pool Kalman layer, EMA, moving
average, HMM, logit Kalman} x {clean, corruption-aware training}) gets a validation score; the best Kalman-family and
best non-Kalman candidates are chosen on validation subjects only and compared on the test subjects with paired
intervals.

**Criteria reported for every dataset that has been run**: clean accuracy and macro-F1, mean accuracy over the 12 corruption conditions,
worst-condition and worst-subject accuracy, parameters, MACs, CPU latency, training time, paired deltas with confidence
intervals, average rank across datasets.

## Hypotheses (H1-H4)

The cross-dataset summary writes one row per dataset to `results/cross_dataset/hypotheses.{csv,md}`. The operational
definitions are:

- **H1 (placement).** A trained Kalman stage on the pooled embedding, applied across consecutive windows (post-pool),
  outperforms a trained Kalman stage along time on the pre-pool feature map. Evidence: `H1_pre_minus_post_trained` =
  mean pre-pool delta minus mean post-pool delta over the 12 corruption conditions; negative values support H1.
- **H2 (heterogeneity).** The effect of a preprocessing step depends on corruption type, severity and model. Evidence:
  number of significant paired deltas vs `none`, how many help/hurt, and how many (model, prep) pairs change sign across
  conditions.
- **H3 (SNR).** After preprocessing, higher signal SNR predicts higher accuracy. Evidence: Spearman correlation between
  `signal_snr_db` and accuracy within (model, corruption, level), whether the highest-SNR preprocessing is also the most
  accurate, and the mean accuracy loss relative to the best step.
- **H4 (gain).** Adaptive-gain Kalman is not uniformly better than fixed-gain Kalman; the difference depends on
  corruption type. Evidence: mean adaptive-minus-fixed accuracy per corruption type, pooled over models and severities.

Current UCI-HAR evidence:

| Hyp. | Evidence | Verdict |
|---|---|---|
| H1 | pre-pool +0.37 fixed / -2.43 adaptive; post-pool -2.84 fixed / -2.14 adaptive; plug-ins -0.08 to +0.34; pre minus post = +1.46 | Not supported: pre-pool beats post-pool when both are trained (+1.46), and the post-pool trained variants are below the plain CNN on average |
| H2 | 63 of 156 comparisons significant, 41 help / 22 hurt, 10 (model, prep) pairs flip sign | Supported: the effect is corruption- and model-specific |
| H3 | 9 of 36 conditions have the highest-SNR step also most accurate; median Spearman rho = 0.60; mean gap 0.51 points | Weakly supported: SNR ranks the steps but is not a sufficient statistic |
| H4 | adaptive minus fixed: noise +0.63, drift +0.46, missing -0.92, spikes +1.03 | Partly supported: adaptive wins noise/spikes/drift narrowly, loses missing samples |

H4 pools mild, moderate and severe conditions, so its deltas are much smaller than the severe-level cells in the
results table.

## Results (UCI-HAR, small networks)

The numbers below come from the completed small-network UCI-HAR run on a Kaggle Tesla T4 (commit `e090241`, 5 seeds).
Models have 20-23K parameters and 0.9-1.2M MACs. Tables are collected by `python -m analysis.summary`; figures are
generated by the `analysis.analyze_*` scripts; the literature table comes from `analysis.analyze_literature`. The
bundle covers UCI-HAR only, so `results/cross_dataset/` has one dataset row and H1-H4 are single-dataset evidence.

<p align="center"><img src="assets/fig_delta_heatmap.png" width="92%"><br>
<em>Paired change in accuracy vs. no preprocessing (points); * marks intervals that exclude 0.</em></p>

**Accuracy (%) at the severe level (subject-averaged, mean of 5 seeds)**

| Model | Prep. | Clean | Noise | Drift | Spikes | Missing |
|---|---|---|---|---|---|---|
| RF | none | 91.1 | 22.0 | 39.2 | 74.9 | 88.3 |
| RF | Butterworth | 91.3 | **59.6** | 37.0 | 88.5 | 87.3 |
| RF | Kalman adaptive | 91.0 | 56.8 | 37.6 | **89.7** | 88.3 |
| CNN | none | 91.4 | 56.8 | 50.6 | 72.9 | 87.5 |
| CNN | Butterworth | 91.3 | **83.0** | 50.4 | 90.1 | 87.8 |
| CNN | Kalman adaptive | 90.6 | 78.6 | 45.8 | **90.3** | 85.5 |
| CNN-LSTM | none | 89.6 | 50.1 | 44.8 | 65.6 | 85.0 |
| CNN-LSTM | Butterworth | 90.2 | **79.4** | 44.8 | 89.2 | 84.7 |
| CNN-LSTM | Kalman adaptive | 89.0 | 71.1 | 45.4 | 88.5 | 81.6 |

Full table (all five preprocessing options: none, Butterworth, Kalman fixed, Kalman adaptive, wavelet):
`analysis/table_severe_accuracy.csv`; paired deltas and 95% bootstrap intervals over subjects: `analysis/paired_vs_none.csv`.
No preprocessing step improves the missing-sample column by more than about one point, and drift gains are at most
1.6 points; the best drift cell (CNN, wavelet, 51.0) is +0.4 over no preprocessing.

**Mean accuracy (%) over the 12 corrupted conditions**

| Model | none | Butterworth | Kalman fixed | Kalman adaptive | Wavelet |
|---|---|---|---|---|---|
| RF | 73.9 | **80.4** | 78.2 | 79.2 | 79.4 |
| CNN | 80.7 | **85.6** | 84.1 | 84.0 | 83.6 |
| CNN-LSTM | 76.7 | **83.4** | 80.9 | 81.0 | 80.9 |

<p align="center"><img src="assets/fig_kf_delta_heatmap.png" width="92%"><br>
<em>Feature-space Kalman variants vs. the plain CNN (V1 signal, V2 pre-pool, V3 post-pool; plug-in and end-to-end).</em></p>

<p align="center"><img src="assets/fig_best_candidates.png" width="88%"><br>
<em>Best-pipeline candidates sorted by validation score (orange = Kalman family).</em></p>

**Comparison with published results (UCI-HAR; splits noted per row)**

| Method | Accuracy (%) | Note |
|---|---|---|
| SVM, 561 features, Anguita et al. 2013 | 96.0 | published; official 21/9 split |
| LSTM-CNN, Xia et al. 2020 | 95.78 | published; 22 training subjects, not the official split |
| 1D convnet, Ronao & Cho 2016 | 94.79 | published (95.75 with FFT features); split details not confirmed in the abstract |
| RBF SVM, 561 features (ours) | 95.62 | reproduces the classical benchmark |
| Random Forest, ~156 features (ours) | 93.50 | pooled; subject mean 93.15; pooled SD 0.19 |
| 1D-CNN (ours) | 93.20 | pooled; subject mean 92.62; pooled SD 1.02, 5 seeds |
| CNN-LSTM (ours) | 91.70 | pooled; subject mean 90.90; pooled SD 0.78, 5 seeds |

Pooled accuracy is the published metric; subject means are over the 9 test subjects; the SD values are the standard
deviation of pooled accuracy across seeds. Published numbers come from single runs with their own protocols; our
networks are trained with a small fixed budget.

<p align="center"><img src="assets/fig_snr_vs_accuracy.png" width="88%"><br>
<em>H3: signal SNR after preprocessing vs. accuracy (each point is one preprocessing step in one condition).</em></p>

### Sensitivity to preprocessing tuning

The parameters in this run were re-tuned on validation subjects and differ from the earlier large-network run
(Butterworth 5 Hz instead of 12 Hz; adaptive Kalman q = 0.2; wavelet level 2, threshold scale 0.5). Under them the
low-pass remains the best noise fix for every model, and the Kalman gains on noise are large (+12.7 fixed, +13.3
adaptive, averaged over models and severities) rather than collapsing to +1 as in the earlier run. What is stable
across both runs is the sign pattern: strongly positive on Gaussian noise and spikes, neutral or negative on drift and
missing samples, an inert pre-pool plug-in, and a post-pool trained layer that only helps drift. The 12
preprocessing x corruption effects also flip sign within 10 (model, step) pairs (H2), so magnitudes should be read as
tuning-dependent and signs as the reproducible part.

## Limitations

- The numbers reported in this README are from the UCI-HAR small-network run. The multi-dataset study is generated by
  `run_all.py` and summarised in `results/cross_dataset/`, but MotionSense, WISDM and PAMAP2 results are not included
  yet.
- Corruptions are **synthetic**. UCI-HAR is distributed already filtered, so the results do not establish robustness
  to raw sensor failure rates.
- The committed main grid uses **window-level corruption and per-window signal filtering**; the feature-space,
  control, noise-aware and best-pipeline families already use stream-level corruption but still apply signal-level
  preprocessing per window. The planned rerun makes the grid stream-level and carries signal-filter state across
  windows; all per-dataset numbers will be regenerated.
- In the current code, non-UCI test subjects are fixed as every third subject. For PAMAP2 that leaves only 3 test, 2
  validation and 4 training subjects; the planned rerun replaces this with 3-fold subject-wise cross-validation.
- Filtering baselines are offline (zero-phase Butterworth, wavelet); the signal-level Kalman filters are causal. In
  the committed run the signal-level filters reset at window boundaries; the post-pool Kalman already carries state
  across windows, and the rerun makes the signal-level filters continuous.
- Only one synthetic corruption model per type. There is no real sensor-failure data and no external robust baseline
  (for example a learned denoiser or a published robust HAR architecture).
- Only one dataset (UCI-HAR) has committed results; the other datasets have 3 seeds when run, and the current
  analyses use subject bootstrap without multiplicity correction.
- The `--size full` option is not supported end to end: the best-pipeline search requires the small models.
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

- UCI-HAR: D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013 (CC BY 4.0, <https://archive.ics.uci.edu/dataset/240>).
- MotionSense: M. Malekzadeh, R. G. Clegg, A. Cavallaro, H. Haddadi, *Mobile Sensor Data Anonymization*, IoTDI 2019 (<https://github.com/mmalekzadeh/motion-sense>).
- WISDM v1.1: J. R. Kwapisz, G. M. Weiss, S. A. Moore, *Activity Recognition using Cell Phone Accelerometers*, SIGKDD Explorations 2011 (<https://www.cis.fordham.edu/wisdm/dataset.php>).
- PAMAP2: A. Reiss, D. Stricker, *Introducing a New Benchmarked Dataset for Activity Monitoring*, ISWC 2012 (CC BY 4.0, <https://archive.ics.uci.edu/dataset/231>).

The datasets are downloaded from their original hosts by `scripts/download_data.py`; none is redistributed here. See `docs/literature_review.md` for the literature this work builds on.

## License

MIT, see [LICENSE](LICENSE).
