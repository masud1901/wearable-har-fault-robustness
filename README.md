# Stress-testing wearable activity classifiers under synthetic sensor faults

This repository contains the paper, code, and saved results for an exploratory study of how sensor faults affect wearable human-activity-recognition (HAR) classifiers.

**Manuscript:** [`paper/main.tex`](paper/main.tex)

**Figure guide:** [`paper/figure_guide.md`](paper/figure_guide.md)

**Software citation:** [`CITATION.cff`](CITATION.cff)

## Study

We apply Gaussian noise, baseline drift, spikes, and missing samples at nine severity levels to UCI-HAR, MotionSense, WISDM v1.1, and PAMAP2. The models are ResNet, InceptionTime, DeepConvLSTM, and a Random Forest. Evaluation is subject-wise.

The primary measure is macro F1 per test subject, averaged equally across subjects. A model's **collapse point** is the interpolated severity at which macro F1 first falls 10 percentage points below its own fault-free baseline; the reported point is the median across seeds. The paper also examines how predicted activity classes concentrate under severe faults.

The study is exploratory: faults are synthetic, source datasets are not uniformly raw, and the analysis was not preregistered. The inputs have dataset-specific preprocessing. Power-normalized comparisons assume unit signal power per standardized channel and should not be read as estimates of real-world failure risk.

## Main findings

- At matched injected power, sparse spikes required more fault power than noise or drift to reach the collapse threshold in all 16 clean-trained dataset--model pairs.
- The most damaging fault varied by dataset and model. The Random Forest often collapsed earlier relative to its own baseline, while absolute corrupted macro F1 was mixed.
- Fault-augmented training delayed collapse in 62 of 64 comparisons where the fault type was represented during training.
- Under level-9 noise on WISDM, predictions concentrated on jogging; the three deep networks also predicted jogging on the corresponding all-zero standardized input with noise added.

See the manuscript's Results and Limitations for qualifications and the complete results.

## Repository layout

- `paper/` — manuscript source, bibliography, active figure files, and figure guide.
- `analysis/` — aggregation and figure-generation scripts for the stress study.
- `experiments/` and `kalmanhar/` — training entry points and model/data utilities used by the stress runs.
- `kaggle/stress_gpu/`, `kaggle/stress_rf/` — GPU and Random Forest Kaggle notebooks.
- `results_kaggle/chain/stress/` — retained result files and summaries used by the paper.
- `docs/course-instructions.pdf` — assignment brief.
- `docs/literature_review.md` — notes on the paper's related-work sources and search limits.

Superseded papers and unrelated experiment outputs are not part of this branch. No automated test suite is retained; the saved results and regeneration commands above are the verification path for the manuscript outputs.

## Setup and data

Python 3.9 or newer is required.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Datasets are not stored in Git. For the signal illustration, download UCI-HAR and point the loader to its extracted directory:

```bash
python scripts/download_data.py --dest data --datasets uci_har
export KALMANHAR_DATA="$PWD/data/UCI HAR Dataset"
```

## Regenerate figures and summaries from saved results

These commands use the retained per-subject result CSVs and prediction arrays. They write generated files to `/tmp` so they do not overwrite the figures included with the paper.

```bash
RESULTS=results_kaggle/chain/stress/results_stress
OUT=/tmp/paper-stress-build
mkdir -p "$OUT"
python -m analysis.stress_summary \
  --results-dir "$RESULTS" --figures "$OUT/figures" \
  --tables "$OUT/tables" --latex "$OUT/latex"
python -m analysis.stress_figures \
  --results-dir "$RESULTS" --figures "$OUT/figures"
KALMANHAR_DATA="$PWD/data/UCI HAR Dataset" \
  python -m analysis.fig_stress_signals --out "$OUT/figures"
```

`analysis.stress_summary` also writes helper table snippets for comparison with the inline manuscript tables. The paper itself compiles from `paper/main.tex` and does not `\input` these copies. The fault-alone table's saved CSVs are retained; recomputing them from model predictions requires checkpoints that are not included in this branch.

## Training runs

The Kaggle notebooks split the GPU and Random Forest jobs. They need a private code-bundle dataset, Kaggle access, and the appropriate accelerator; details are in [`kaggle/README.md`](kaggle/README.md). The checked-in notebook commit is the commit used for the recorded run. Update its `COMMIT` value only after placing the desired source commit in the private bundle.

## Compile the manuscript

Upload `paper/` to Overleaf and compile `main.tex` with pdfLaTeX and BibTeX. No compiled paper PDF is stored here. Fill the author, affiliation, and email placeholders and verify the venue page limit before submission.
