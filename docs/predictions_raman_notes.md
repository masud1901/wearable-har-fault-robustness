# Notes on the frozen predictions (deviations and disclosures)

The predictions in `predictions_raman.md` are frozen (tag `predictions-frozen`) and are not edited.
This file records issues found after freezing. Each note is dated and committed before any model is
trained on the Raman data, so no note can be informed by results.

## N1. Clean and dusty test sets differ in mineral composition (2026-11-27, before any training)

Found while checking the data loader (label counts only; no model had been trained).

After the pre-registered exclusion of labels that are not training classes, the two test sets are:

| Mineral | Clean (0% dust) | Dusty (50% dust) |
|---|---|---|
| quartz | 5951 | 1970 |
| albite | 1398 | 2049 |
| hornblende | 879 | 22 |
| biotite | 88 | 120 |
| muscovite | 502 | 2 |
| forsterite | 702 | 1747 |
| augite | 4091 | 4200 |
| enstatite | 132 | 0 |
| anorthite | 3537 | 0 |
| microcline | 2166 | 4322 |
| calcite | 400 | 400 |
| gypsum | 16 | 0 |
| quartz+albite | 44 | 88 |
| forsterite+augite | 44 | 0 |
| forsterite+albite | 30 | 3 |
| **total** | 19980 | 14923 |
| excluded (label "Unknown") | 0 | 4817 |

**Consequences.**
1. The pre-registered dust drop, Delta = accuracy(clean) - accuracy(dusty), mixes the effect of dust with
   the change in mineral mix, because per-class difficulty differs.
2. A third of the dusty spectra are labelled "Unknown" by the dataset authors and are excluded. These are
   plausibly the spectra most obscured by dust, so dusty accuracy on the remaining spectra is likely
   optimistic, and Delta is likely understated.

**What will be reported.**
- The pre-registered Delta, exactly as defined, with verdicts on R0-R11 based on it.
- Alongside it, labelled as a supplementary analysis that was not pre-registered but is fixed here before
  any results: the **composition-matched dust drop**, Delta_m. It is computed over the classes present in
  both test sets with at least 50 spectra in each (quartz, albite, biotite, forsterite, augite, microcline,
  calcite; quartz+albite has only 44 clean spectra and is left out), as the difference in macro-averaged per-class accuracy, each class weighted by
  its number of clean spectra.
- Verdicts are also stated under Delta_m. Wherever the two disagree, both are reported and the
  disagreement is discussed.
- The 4817 excluded spectra are reported as a count. Their predicted class distribution is shown
  descriptively; they have no ground truth, so they are not scored.

## N2. Cosmic-ray definition implemented literally (2026-11-27, before any training)

The first Kaggle run stopped in its preflight unit tests, before any model was trained: the implementation
had added a rule for 2-pixel events, which also flagged the tops of sharp Raman bands. The frozen text
defines a cosmic-ray pixel as one "more than 10 robust standard deviations above a 7-point running median
whose two neighbours are both below half its excess". Taken literally, this flags only isolated 1-pixel
events; the parenthetical "(width of 1-2 pixels)" in the frozen text is not consistent with the rule itself.
The rule is now implemented literally, without the 2-pixel extension. This affects the cosmic-ray index
(R5 strata) and the despiking filter. 2-pixel cosmic rays are not counted and not removed.

## N3. How R10 is evaluated (2026-11-27, before the R10 run)

R10 says the direction of R1-R3 holds for at least 4 of the 5 published Raman models. It is evaluated as
follows, fixed before any of these models was trained on MLROD:

- R1, R2 and R3 are evaluated per model with exactly the frozen thresholds; R10 is supported if each of
  R1, R2 and R3 holds for at least 4 of the 5 models (DeepCNN, SANet, RamanNet, the Transformer (ViT) and
  RamanFormer). This is reported under both Delta and Delta_m.
- The models are the unchanged code of Sineesh & Kamsali (MIT License), trained with the settings of
  their MLROD scripts: Adam, learning rate 1e-3 (DeepCNN, SANet, RamanNet), 1e-5 (ViT, patch 128) and 1e-4
  (RamanFormer), batch 128 (32 for RamanFormer), up to 40 epochs with early stopping after 10 epochs without
  improvement; RamanNet keeps its 0.5 cross-entropy + 0.5 triplet loss. Differences from their scripts: the
  epoch is chosen on our clean validation blocks (as for every model in this study), mixed precision is
  used on the GPU, and the inputs, augmentation and ALS filter are exactly those of the main Raman run.
- ResNet (Ho et al. 2019; 6 stages x 2 residual blocks, width 100, Adam lr 1e-3 with betas (0.5, 0.999),
  patience 5, up to 30 epochs, batch 128 instead of their demo's 10) is added as an extra model and is not
  counted for R10.
- Only the four defences R1-R3 need are trained: none, ALS, full augmentation, augmentation without
  background; three seeds each. The ALS parameters are those tuned in the main run
  (configs/tuned/mlrod.json).

## N4. Incomplete R10 run (2026-11-29, written after the R10 results were seen)

The R10 notebook hit Kaggle's session time limit before finishing. DeepCNN, SANet, RamanNet and ResNet have
all three seeds; ViT and RamanFormer have seeds 0 and 1 only (seed 2 was cut off). The pre-registration
asked for three seeds per configuration. R10 is reported on the available seeds, with this deviation
stated; it was not rerun. With the per-model verdicts at 0 of 5 for R2 and R3, a third seed for two models
cannot change R10 ("not supported"). This note is a disclosure of an execution problem, not an analysis
choice, and it is dated after the results to make that clear.
