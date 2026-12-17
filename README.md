# Robustness of Wearable Activity Recognition Models Under Synthetic Sensor Faults: Severity-Dependent Performance and Prediction Shifts

Official code, compact results, and report source for a study of how wearable human activity recognition (HAR) classifiers behave under synthetic sensor faults.

## Overview

Wearable activity recognition models are often evaluated on clean data, but real sensor streams may contain noise, baseline drift, transient spikes, or missing samples. We evaluate three deep architectures (ResNet, InceptionTime, and DeepConvLSTM) and a Random Forest classifier using handcrafted features on four wearable HAR datasets:

- UCI-HAR
- MotionSense
- WISDM v1.1
- PAMAP2

Each fault type is applied independently at nine severity levels using subject-wise train/validation/test splits. We define a model's **collapse point** as the first severity level at which macro F1 falls at least 10 percentage points below its fault-free baseline. We also examine prediction distributions, class-wise recall, and fault-augmented training.

## Key findings

- Under clean training, sparse spikes require more injected power than Gaussian noise or baseline drift to cause collapse in all 16 dataset–model pairs.
- The most damaging additive fault varies across datasets and model types; drift is worst for the deep networks on three datasets, while noise is worst for the deep networks on WISDM and for the forest on all four datasets.
- Relative to their clean baselines, Random Forest models reach collapse earlier than deep networks under noise and drift on all four datasets and under spikes on three, although their absolute macro F1 under corruption is not always lower.
- Fault-augmented training delays collapse in 62 of 64 dataset–model–fault cases.
- Under level-9 Gaussian noise on WISDM, every model–seed run assigns more than 99.8% of test windows to jogging; the fault-alone control also produces jogging as the top predicted class.

The full report source is in [`report/paper_cvpr/`](report/paper_cvpr/).

## Repository layout

```
kalmanhar/                  Core package: data loaders, stream corruption, models,
                            Kalman layers, preprocessing, temporal stages, metrics, warning scores
experiments/                Experiment runners (stress test and its helper definitions)
analysis/                   Result aggregation, figures, tables, and class-bias diagnostics
results/stress/             Compact stress-test outputs (CSVs, prediction arrays, summaries)
report/paper_cvpr/          Report LaTeX source, figures, bibliography, and compile notes
kaggle/                     Kaggle notebooks for the GPU and Random Forest runs
configs/                    Tuned preprocessing parameters
scripts/                    Dataset download helper
tests/                      Unit tests
```

## Setup

```bash
git clone https://github.com/masud1901/wearable-har-fault-robustness.git
cd wearable-har-fault-robustness
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py --dest data
```

The datasets are downloaded from their original hosts; none is redistributed in this repository. The download placeholder `data/` is ignored by Git.

## Reproducing the reported outputs

The stress-test outputs are included under `results/stress/`. To regenerate the summary tables and figures from those saved outputs:

```bash
python -m analysis.stress_summary \
  --results-dir results/stress/results_stress \
  --figures results/stress/figures \
  --tables results/stress/summary \
  --latex results/stress/summary/latex

python -m analysis.stress_figures \
  --results-dir results/stress/results_stress \
  --figures results/stress/figures
```

To rerun the stress-test experiments themselves, see `experiments/run_breakdown.py`:

```bash
python -m experiments.run_breakdown --help
```

The Kaggle notebooks in `kaggle/stress_gpu/` and `kaggle/stress_rf/` show the exact remote run setup used for the deep-network and Random Forest experiments.

An optional exploratory class-bias diagnostic is in `analysis/why_class.py`; its saved outputs are in `results/stress/why_class/`. Re-running it requires clean-trained model checkpoints, which are not included in the repository.

## Tests

```bash
python -m pytest tests -q
```

Some tests require the downloaded datasets and are skipped when those files are unavailable.

## Paper source

The report source and build instructions are in [`report/paper_cvpr/README.md`](report/paper_cvpr/README.md). Upload the `report/paper_cvpr/` folder to Overleaf and compile `main.tex` with pdfLaTeX + BibTeX.

## Data

- **UCI-HAR**: D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013 (CC BY 4.0, https://archive.ics.uci.edu/dataset/240).
- **MotionSense**: M. Malekzadeh, R. G. Clegg, A. Cavallaro, H. Haddadi, *Mobile Sensor Data Anonymization*, IoTDI 2019 (https://github.com/mmalekzadeh/motion-sense).
- **WISDM v1.1**: J. R. Kwapisz, G. M. Weiss, S. A. Moore, *Activity Recognition using Cell Phone Accelerometers*, SIGKDD Explorations 2011 (https://www.cis.fordham.edu/wisdm/dataset.php).
- **PAMAP2**: A. Reiss, D. Stricker, *Introducing a New Benchmarked Dataset for Activity Monitoring*, ISWC 2012 (CC BY 4.0, https://archive.ics.uci.edu/dataset/231).

## Citation

```bibtex
@software{masud2026wearableharfault,
  author = {Masud, Md Akmol},
  title  = {Robustness of Wearable Activity Recognition Models Under Synthetic Sensor Faults: Severity-Dependent Performance and Prediction Shifts},
  year   = {2026},
  url    = {https://github.com/masud1901/wearable-har-fault-robustness}
}
```

## License

Code is released under the MIT License; see [`LICENSE`](LICENSE).
