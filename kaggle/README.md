# Running the study on Kaggle

> **Updated 2 December 2026.** The phases below describe the original study and are finished. Later experiments each
> have a folder here (`kaggle/<name>/` with `kernel-metadata.json` and a notebook). The repository is private, so those
> notebooks read the code from the private dataset `masud1901/kalman-har-code-bundle`: see
> [`docs/HANDOFF.md`](../docs/HANDOFF.md) for the steps and the current token location.

The full study needs a GPU and a few hours of wall clock. `run_kaggle.py` wraps `run_all.py` for a
Kaggle notebook: it reports the environment, downloads the requested datasets with retries, runs
tuning + per-seed experiments + analyses under a time budget, and writes one bundle.

## Notebook settings

- Accelerator: **GPU T4 x2**
- Internet: **On**
- Timeout: 12 h (the maximum)

Open [`notebooks/kaggle_run.ipynb`](../notebooks/kaggle_run.ipynb), edit the parameters cell, and run
all cells. Phases below. Each phase is a separate notebook version because the GPU session is capped.
A full phase takes roughly 3-4 h of wall clock, comfortably inside the 12 h kernel cap.

| Phase | `DATASETS` | Seeds | `BUDGET_MIN` | Scope |
|---|---|---|---|---|
| A | `["uci_har"]` | 5 | 600 | full UCI-HAR pipeline, including the literature final fit |
| B | `["motionsense", "wisdm"]` | 3 | 600 | one dataset per GPU |
| C | `["pamap2"]` | 3 | 480 | largest dataset |

### Phase status

All three phases have results in `results_kaggle/`. Do **not** launch two phases at the same time on one Kaggle
account: early B/C runs exited after about 7 s without executing a cell.

`COMMIT` is set in the settings cell of `notebooks/kaggle_run.ipynb` and defaults to `None`. When set,
it must be the **full 40-character** hash: `git fetch --depth 1 origin <hash>` does not accept a
short hash.

Output: `/kaggle/working/results_bundle.zip` (CSV, figures, tables, logs, environment). Download it
from the notebook output panel, or through the Kaggle MCP when the connection has the `kernels.get`
scope (otherwise use the CLI output command or the progress relay; see below).

## Kaggle CLI

Install and authenticate:

```bash
pip install kaggle
# or, when `six` is missing:
uv tool install --with six kaggle

kaggle auth login                                   # browser/OAuth flow
# OR create a token and store it at ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json                     # the token file must not be world-readable
```

Operational commands:

```bash
kaggle kernels list --mine
kaggle kernels status <owner>/<slug>
kaggle kernels output <owner>/<slug> -p out          # download outputs
kaggle kernels pull <owner>/<slug> -p dir -m         # notebook + metadata
kaggle kernels push -p <dir>                         # requires kernel-metadata.json
```

`kaggle kernels push` requires a `kernel-metadata.json` in the target directory; each `kaggle/<name>/` folder has one.

## Command line (same thing outside a notebook)

```bash
git clone https://github.com/masud1901/wearable-har-fault-robustness.git && cd wearable-har-fault-robustness
python kaggle/run_kaggle.py --datasets uci_har --budget-min 600 \
    --data-dir data --out-dir results --zip results_bundle.zip
```

The `/kaggle/working/...` paths used by the notebook and the runner defaults apply only inside
Kaggle; on a local machine pass `--data-dir data --out-dir results` as above.

Useful switches: `--quick` (smoke test), `--skip-tune`, `--skip-extras` (skip corruption-aware
training), `--jobs N` (parallel training processes per GPU, default 2), `--force`, and
`--parallel-datasets` / `--no-parallel-datasets` (one dataset per GPU; parallel is the default when
at least 2 GPUs are visible and more than one dataset is requested).

`--skip-tune` reuses `results/<dataset>/tuned_params.json` when present. Otherwise `cfg.load_tuned`
falls back to the single UCI-tuned `configs/tuned_params.json`, which is unsafe for
MotionSense/WISDM/PAMAP2. Tune per dataset, or merge the per-dataset results first.

Merge the per-phase bundles locally and regenerate the cross-dataset tables:

```bash
python scripts/merge_results.py --zips results_bundle_*.zip --dest results --analyse
```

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
  690-700 MB compressed / 2.9 GB extracted.

## Progress relay (when the MCP cannot read Kaggle outputs)

The Kaggle MCP is documented at <https://www.kaggle.com/docs/mcp>. Its OAuth tokens need the
`kernels.get` scope; without it, notebook output/status calls answer
`Permission 'kernels.get' was denied`. `run_kaggle.py` can then report through a webhook (or you can
use the CLI `kaggle kernels output` command instead):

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

The notebook has `RELAY_WEBHOOK` and `UPLOAD_RESULTS` at the top. `RELAY_WEBHOOK` defaults to `None`;
set it to your own webhook if you need progress events. Never commit a live webhook token. Note that
`--upload-results` (and `UPLOAD_RESULTS = True`) uploads the bundle to a public host, so make sure it
contains nothing confidential before enabling it. The bundle is still written to `/kaggle/working`
either way.

## Reading a finished session without the relay

When the MCP client can call `list_notebook_session_output`, it returns the session `log` (a JSON
list of stream chunks) and a signed `kaggleusercontent.com` URL for every file under
`/kaggle/working`, including `results_bundle.zip`. Those URLs need no Kaggle token, so a run can be
monitored and its bundle downloaded even when `download_notebook_output` is denied. This still
requires the `kernels.get` scope; if it is missing, use the relay or `kaggle kernels output`.
