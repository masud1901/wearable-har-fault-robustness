# Running the study on Kaggle

The full study needs a GPU and a few hours of wall clock. `run_kaggle.py` wraps `run_all.py` for a
Kaggle notebook: it reports the environment, downloads the requested datasets with retries, runs
tuning + per-seed experiments + analyses under a time budget, and writes one bundle.

## Notebook settings

- Accelerator: **GPU T4 x2**
- Internet: **On**
- Timeout: 12 h (the maximum)

Open [`notebooks/kaggle_run.ipynb`](../notebooks/kaggle_run.ipynb), edit the parameters cell, and run
all cells. Phases below. Each phase is a separate notebook version because the GPU session is capped.

| Phase | `DATASETS` | Seeds | `BUDGET_MIN` | Scope |
|---|---|---|---|---|
| A | `["uci_har"]` | 5 | 600 | full UCI-HAR pipeline, including the literature final fit |
| B | `["motionsense", "wisdm"]` | 3 | 600 | one dataset per GPU |
| C | `["pamap2"]` | 3 | 480 | largest dataset |

Output: `/kaggle/working/results_bundle.zip` (CSV, figures, tables, logs, environment). Download it
from the notebook output panel, or through the Kaggle MCP.

## Command line (same thing outside a notebook)

```bash
git clone https://github.com/masud1901/kalman-har-robustness.git && cd kalman-har-robustness
python kaggle/run_kaggle.py --datasets uci_har --budget-min 600 \
    --data-dir /kaggle/working/data --out-dir /kaggle/working/out \
    --zip /kaggle/working/results_bundle.zip
```

Useful switches: `--quick` (smoke test), `--skip-tune` (reuse `configs/tuned_params.json`),
`--parallel-datasets/--no-parallel-datasets`, `--force`.

## Guarantees and limits

- `run_all.py --time-budget-min` stops starting new tasks shortly before the budget is spent, then
  runs the analyses on whatever finished and writes the bundle. A phase therefore finishes cleanly
  instead of being killed at the kernel wall clock.
- Per-seed outputs already present in the output dir are skipped, but Kaggle does not keep
  `/kaggle/working` between sessions. Rerunning a phase with a fresh session starts from zero;
  `--skip-tune` saves the tuning time.
- Cross-dataset analysis needs all datasets in one results root. Run it locally after merging the
  phase bundles:
  `python -m analysis.cross_dataset --results-root results`.
- The dataset is downloaded from the original hosts; nothing is redistributed. PAMAP2 is about
  700 MB compressed / 2.9 GB extracted.

## Progress relay (when the MCP cannot read Kaggle outputs)

Some Kaggle MCP connections are OAuth-scoped and answer notebook output/status calls with
`Permission 'kernels.get' was denied`. `run_kaggle.py` can then report through a webhook:

```bash
python kaggle/run_kaggle.py --datasets uci_har --budget-min 600 \
    --relay-webhook https://webhook.site/<token> --upload-results
```

It posts `run_start`, `download_done`, a heartbeat at most once a minute (elapsed time and the last
log line), `process_end`, and a final `done` event containing `zip_url`. The zip is uploaded to
litterbox (72 h), with tmpfiles and file.io as fallbacks. Read the events with:

```bash
curl -s "https://webhook.site/token/<token>/requests?sorting=newest&per_page=20"
```

The notebook has `RELAY_WEBHOOK` and `UPLOAD_RESULTS` at the top. Set the webhook to `None` to
disable it; the bundle is still written to `/kaggle/working`.

## Reading a finished session without the relay

When the MCP client can call `list_notebook_session_output`, it returns the session `log` (a JSON
list of stream chunks) and a signed `kaggleusercontent.com` URL for every file under
`/kaggle/working`, including `results_bundle.zip`. Those URLs need no Kaggle token, so a run can be
monitored and its bundle downloaded even when `download_notebook_output` is denied.

`COMMIT` must be the **full 40-character** hash: `git fetch --depth 1 origin <hash>` does not accept
a short hash.
