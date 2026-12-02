# Kaggle run status

> **Historical (26 November 2026).** Phase C and many later runs have since finished; the "merge when C is done" step
> and the quota figures below are out of date. Current state: [`docs/HANDOFF.md`](../docs/HANDOFF.md).

Updated: 2026-11-26 (after server restart; Phase A and B results recovered from signed Kaggle output URLs)

## Phase A — UCI-HAR: COMPLETE

- Notebook: https://www.kaggle.com/code/masud1901/kalman-har-uci-har-phase-a
- Commit `e090241`, Tesla T4, **1778.7 s (29m 40s)**, 5 seeds, 0 failed tasks.
- Bundle: `results_kaggle/uci_har/results_bundle.zip` (2.0 MB, 136 files, verified)
- Extracted: `results_kaggle/uci_har/extracted/out/`
- Metadata: `results_kaggle/uci_har/kaggle_run_status.json`
- Tuning: Butterworth 5 Hz; fixed (0.5, 2.0); adaptive (0.2, 1.0); wavelet level 2 / 0.5.
- SVM 561 features: 95.62% pooled.
- Best pipeline: `transformer|aug|hmm` (non-Kalman); Kalman minus non-Kalman -0.63 pts, CI [-1.53, 0.56].
- Summary/report details are in `results_kaggle/uci_har/extracted/out/uci_har/results_summary.md`.

## Phase B — MotionSense + WISDM: COMPLETE

- Notebook: https://www.kaggle.com/code/masud1901/kalman-har-motionsense-wisdm-phase-b (v3, relay was disabled in that version)
- **20355.7 s (5h 39m)**, 3 seeds per dataset, return code 0, 0 download failures.
- Bundle: `results_kaggle/motionsense_wisdm/results_bundle.zip` (4.1 MB, 169 files, verified)
- Extracted: `results_kaggle/motionsense_wisdm/extracted/out/`
- Metadata: `results_kaggle/motionsense_wisdm/kaggle_run_status.json`
- Both datasets have all three seeds and full analysis outputs (grid, feature Kalman, controls, noise-aware, best, summaries).
- `zip_url` was null (public upload failed), but the bundle was retrieved from the signed Kaggle output URL.

## Phase C — PAMAP2: LAUNCHED 2026-11-26

- Notebook: https://www.kaggle.com/code/masud1901/kalman-har-pamap2-phase-c (v2)
- `DATASETS = ["pamap2"]`, 3 seeds, budget 480 min, commit `e090241`, relay enabled.
- Session state at last check: queued/just started. Expected runtime ~2-4 h (largest dataset).

## Merge when C is done

```bash
python scripts/merge_results.py \
  --zips results_kaggle/*/results_bundle.zip \
  --dest results_kaggle/merged --analyse
```

Then generate the final multi-dataset findings from `results_kaggle/merged/cross_dataset/`.

## Quota

GPU used 64,583 s of 108,000 s this week (resets 2026-11-28); 0 s reserved.
