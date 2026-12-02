# Predictions: where sensor classifiers break, and can they warn us without labels?

**Status (2026-12-01): exploratory expectations, not a frozen contract.** This is a stress-test exploration, not a
new proposal. These are the expectations written before the runs (so we can see where we were wrong), with the
metrics and alarm rule fixed in advance; results are reported as exploratory. Main model: standard 1D ResNet
(small CNN as a comparison). Plan: `/home/masud1901/.claude/plans/no-we-are-not-snazzy-journal-of-7abf37c4-d718-4b71-a37a-c5c4d772e8d0.md`;
literature context: `docs/literature_breakdown.md`. Implementation: `experiments/run_breakdown.py`,
`kalmanhar/warn.py`, `analysis/analyze_breakdown.py`. The earlier frozen predictions stay frozen.

## 1. Question

For a sensor classifier under a growing fault, (a) at what severity does it break, and (b) can a score
computed from **unlabeled** test inputs alone raise an alarm before or at that point, without any label and
without a clean copy of the input?

## 2. Design

**Datasets and models.** UCI-HAR (5 seeds), MotionSense, WISDM, PAMAP2 (3 seeds each). 1D-CNN (primary) and CNN-LSTM.
Training regimes: clean training and augmentation with all four faults. Same splits, windows and
validation-only selection as the earlier wearable study. Loss study (Sec. 5, B8): 1D-CNN on UCI-HAR and
MotionSense with cross entropy, focal loss ($\gamma=2$) and cross entropy plus triplet loss (0.5 + 0.5, semi hard).

**Dense faults.** Four faults at 9 severities each, applied to stitched continuous recordings exactly as in
the earlier study (same code):
- noise, SNR in dB: 30, 20, 15, 10, 5, 2.5, 0, -2.5, -5;
- drift, amplitude: 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4;
- spikes, (rate, magnitude): (0.001,2), (0.002,2), (0.005,3), (0.01,3), (0.02,4), (0.03,4), (0.05,5), (0.08,5), (0.12,6);
- missing samples, fraction of each window: 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6.

**Unit.** A *batch* is all test windows of one subject under one condition (dataset, model, seed, regime,
fault, severity). A batch is *broken* if its subject accuracy is at least 10 points below that subject's accuracy
on the clean recording; it is *harmless* if the drop is below 2 points. The *breakdown point* S10 of a
(dataset, model, seed, regime, fault) is the lowest severity index at which the subject averaged accuracy
is at least 10 points below clean, by linear interpolation between levels (95% bootstrap interval over subjects).

**Label free detectors** (scores computed from the unlabeled windows of a batch only; higher means worse):
- MSP: 1 - mean maximum softmax probability (Hendrycks & Gimpel).
- ATC: 1 - the fraction of windows above the confidence threshold fitted on clean validation (Garg et al.),
  using the maximum softmax probability.
- Mahalanobis (primary): mean over windows of the smallest Mahalanobis distance of the penultimate embedding
  to the class means, tied covariance fitted on training embeddings (Lee et al.), no input preprocessing.
- Frechet: Frechet distance between the batch's embedding Gaussian and the clean validation one.
- Disagreement: fraction of windows on which the model's prediction differs from that of the same
  configuration trained with another seed.
- Oracle (upper bound, not deployable): paired cosine stability to the clean copy of each window.

**Alarm rule (identical for all detectors).** The threshold is the 95th percentile of the detector's score over
bootstrap batches of clean validation windows (size equal to a median test subject). No fault data are used
to set it. A batch raises an alarm when its score exceeds the threshold. Alarm severity of a
(dataset, model, seed, regime, fault) is the lowest severity at which at least half of the subject batches alarm.

**Metrics.** AUROC of score for broken versus not broken batches; false alarm rate on harmless batches;
detection rate on broken batches; lead = (index of S10) - (index of first alarm), positive when the alarm comes
before the breakdown; Spearman correlation of score with batch accuracy within each fault.

## 3. Primary predictions (synthetic faults)

Let AUROC be computed per dataset, pooled over models, seeds, regimes and severities of one fault.

- **B1 (distance beats confidence).** For noise and drift, Mahalanobis AUROC exceeds MSP AUROC by at least 0.05
  on each of the four datasets.
- **B2 (it works for slow and broadband faults).** Mahalanobis AUROC is at least 0.85 for noise and for drift on
  each dataset.
- **B3 (few false alarms).** On harmless batches the Mahalanobis alarm rate is at most 10% (the threshold targets 5%).
- **B4 (it warns in time).** For noise and drift, the Mahalanobis alarm severity is at or before S10 for at
  least 70% of (dataset, model, seed, regime, fault) cases.
- **B5 (expected failure).** For spikes and missing samples, Mahalanobis AUROC is below 0.7 on at least two of
  the four datasets: these faults move the embedding little relative to the damage they do.
- **B6 (defences move the breakdown, the alarm follows).** Augmentation moves S10 to a higher severity for
  noise and drift on every dataset, and Mahalanobis alarm severity moves with it: the Spearman correlation between
  score and batch accuracy within a fault is at least 0.8 for both the clean and the augmented regime.
- **B7 (no free lunch).** No single detector has the highest AUROC for all four faults on all four datasets.
- **B8 (training loss; UCI-HAR and MotionSense, 1D-CNN).**
  - (a) Focal loss lowers expected calibration error relative to cross entropy and raises the MSP and ATC AUROC
    for noise and drift by at least 0.03.
  - (b) Cross entropy plus triplet loss does not change Mahalanobis AUROC for noise and drift by more than 0.03
    (no consistent gain, in line with Genc et al. on images).
  - (c) Breakdown points S10 differ by less than one severity level between the three losses.

## 4. Predictions on real faults

- **B9 (wearable, PAMAP2).** In the clean-trained 1D-CNN, the Mahalanobis score of the subject 108 batch exceeds
  that of subjects 102 and 105 in at least 90% of seeds and bootstrap resamples, and subject 108's alarm fires.
- **B10 (Raman, MLROD).** Using the main-run 1D-CNN and the published models of R10, the Mahalanobis score separates
  batches (200 spectra) of dusty slabs from batches of clean slabs with AUROC at least 0.9, and the alarm rate
  on clean batches is at most 10%.
- **B11 (Raman, failure).** On the dusty batches, accuracy and score are rank correlated (Spearman) at least 0.5
  across batches within a model.

## 5. What would count against the idea

- B2 or B4 failing means no label free score warns reliably, even for noise and drift.
- B1 failing means distance in embedding space gives no advantage over confidence for sensor faults.
- B9 or B10 failing means the warning works on synthetic faults but not on real ones, the most important failure.

Each failure is reported with its numbers.

## 6. Known limitations

- Batches are subjects, so there are only 3 to 9 per dataset per condition; intervals are over subjects and seeds.
- Faults are applied one at a time. Combined faults are future work.
- PAMAP2 has three test subjects, one of which carries the real fault of B9.
- The score of a "broken" batch depends on the 10 point definition; a sensitivity analysis with 5 and 20 points is reported.

## 7. Amendment (2026-12-02): alarm calibration changed after seeing results

The first run (`results_kaggle/chain/breakdown/`) alarmed on far more clean batches than the 5% target, so its alarm
rates and lead times are not used. Changed after seeing that run, for the rerun (the text above is unchanged):
- each bootstrap calibration batch is drawn from **one** validation subject (equal numbers per subject), not from all
  validation windows pooled; batch size is a median test subject, capped at that subject's window count;
- the Frechet reference Gaussian comes from **training** embeddings, not validation embeddings. This changes the
  Frechet score itself, so its AUROC is not comparable with the first run;
- unchanged: the disagreement threshold is still taken from random batches of clean **test** windows, which departs
  from the alarm rule above. Its alarm rates and lead times should not be reported.

There are few validation subjects (2 on PAMAP2), so the 5% target is not guaranteed after this change either.

Related: since 2026-12-02 the study is framed in `research_statement.md` (collapse points and class bias). That framing
was written after the first run and does not replace or alter the expectations above.

## 8. Second run: what changed (2026-12-02, recorded before it started)

- Models: 1D ResNet, InceptionTime (one network per seed), DeepConvLSTM, and a Random Forest on hand-crafted features
  as the non-deep reference. The small CNN is not run.
- Each (dataset, seed, model) is one job with its own output files. GPU jobs: `kaggle/stress_gpu/` (priority order and
  time budget in its first cell; jobs that do not fit are skipped). Forest: `kaggle/stress_rf/`, CPU only.
- The Mahalanobis distance is computed with a whitening matrix instead of a triple `einsum`; a test checks the values
  agree. Calibration changes are in Sec. 7.
- Inputs are the **same partly processed data as the first run**, with faults added after normalisation. The
  unfiltered-signal question of `research_statement.md` is **not** addressed by this run.
- Unequal seed counts across datasets and models are possible, because of the weekly GPU quota.
