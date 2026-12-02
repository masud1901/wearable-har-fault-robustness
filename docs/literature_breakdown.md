# Literature check: label-free breakdown warning for sensor classifiers

Written 2026-12-01 before any experiment. Sources were read as search results or abstracts; only the
claims quoted here were used, and every reference must be checked against its full text before it is cited.

## What already exists

**Label-free accuracy estimation under distribution shift (images).**
- Hendrycks & Gimpel (2017, arXiv 1610.02136): maximum softmax probability as the baseline for detecting
  misclassified and out-of-distribution inputs.
- Lee et al. (2018, NeurIPS, arXiv 1807.03888): Mahalanobis distance to class conditional Gaussians fitted
  on intermediate features; hyperparameters tuned on in-distribution data only.
- Deng & Zheng (2021, CVPR, arXiv 2007.02915): estimates accuracy on unlabeled test sets; accuracy is strongly
  negatively correlated with the Frechet distance of features from the training set (about -0.91 to -0.95,
  but this needs a meta-dataset of shifted datasets).
- Guillory et al. (2021, ICCV, arXiv 2107.03315): difference of confidences.
- Garg et al. (2022, ICLR, arXiv 2201.04234): Average Thresholded Confidence (ATC): a threshold on confidence
  is fitted on labeled source validation data and accuracy is predicted as the fraction of unlabeled target
  examples above it. The same paper shows that accuracy estimation is as hard as finding the optimal
  predictor, so every method needs assumptions.
- Roschewitz et al. (ICCV workshops 2023, arXiv 2308.07223): confidence based estimators become unreliable
  with distance from the source distribution; a distance based filter helps.
- A 2023 study (source not yet identified; seen only in a search summary, so do not cite until found):
  confidence and smoothness scores fail to beat simple model agreement scores under corruptions (CIFAR-10-C).

**Label-free estimation in mobile and wearable sensing.**
- DAPPER (Gong et al., IMWUT 2023, arXiv 2111.11053): estimates the accuracy of a personalised model on
  a new user from unlabeled data, using mutual information between inputs and outputs; four real sensing
  datasets, six baselines. Shift considered: user and device domain shift, not sensor faults.
- REFIT (Tang, arXiv 2610.08991, 2026-10): undoes wearable sensor placement shifts (left/right wrist, re-attachment)
  without labels by fitting a family of axis reflections and rotations, and gates the fix with a label free
  accuracy estimate. **This overlaps our PAMAP2 left handed finding and does it better**: our magnitude
  prior is only a demonstration of the principle, not a competing method, and the paper must say so and cite it.

**Training objective and embedding quality.**
- Mukhoti et al. (NeurIPS 2020, arXiv 2002.09437): focal loss gives better calibrated networks than cross
  entropy and helps out-of-distribution detection. Relevant because calibration error drives the error of
  confidence based estimators.
- Genc, Ozdemir, Akbas (arXiv 2603.07571, 2026): on image benchmarks, triplet, prototype and average precision
  losses match cross entropy in accuracy, but cross entropy gives the most consistent near and far
  out-of-distribution detection. No head to head corruption results found for triplet versus cross entropy.

## What I did not find
- A study that sweeps **dense severity** of sensor faults, defines a **breakdown point** (accuracy 10
  points below clean), and asks whether label-free scores warn **before** that point.
- A held out **fault type** protocol for the detector.
- Label free breakdown warning evaluated on a **real wearable sensor fault** and on **raw Raman spectra**.
- A comparison across training losses of how well label-free scores track breakdown on sensor data.

These absences are "not found in a limited search", not proof of novelty. A fuller search (IEEE Xplore,
Google Scholar, UbiComp and IMWUT proceedings) is needed before submission.

## Consequences for the plan
1. The detector baselines must be the published ones (MSP, ATC, Mahalanobis, Frechet, model disagreement),
   not only our embedding stability, which needs a clean twin and so cannot be deployed.
2. DAPPER and REFIT must be cited and discussed; REFIT in particular for PAMAP2 subject 108.
3. The claim is about **sensor faults and breakdown points**, not a new estimator. The honest outcome may
   be that existing estimators work for some faults (noise, drift) and fail for others (spikes, missing samples).
4. Loss function (cross entropy, focal, cross entropy plus triplet) is a legitimate factor: it changes both
   calibration (confidence based scores) and embedding geometry (distance based scores).

## Not yet searched (added 2026-12-02, for `research_statement.md`)

- Which sensor faults harm activity classifiers most, compared at equal severity, and how often each severity occurs
  in real hardware.
- Per-class (activity) robustness under corruption: which classes absorb errors. From memory only, class-wise
  robustness differences have been studied on images; no source has been read or verified.
