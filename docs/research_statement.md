# Research statement: which sensor faults matter?

**Collapse points and class bias of activity classifiers on unfiltered signals**

Status (2026-12-02): exploratory. Written **after** seeing the first stress-test run, so Section 5 gives informed
expectations, not blind predictions. Novelty has not been checked. Not yet confirmed with the course instructor.

## 1. Motivation

Deep activity classifiers fail if a sensor signal is corrupted badly enough. That they fail is not informative. A user
of such a system needs to know how soon it fails, which faults get it there, and what it reports once it has failed.
A fault the model tolerates over any realistic range can be ignored; a fault that breaks it early needs a defence. A
failed classifier that keeps reporting one particular activity is also a different problem from one that errs at random.

## 2. Statement

This study injects controlled faults into wearable sensor signals and raises their severity to find where each
classifier collapses, which activities absorb the errors, and whether filtering or fault-augmented training delays the
collapse. The aim is to separate faults that need attention from faults a model tolerates.

## 3. Definitions

- **Collapse (breakdown point):** the severity at which subject-averaged accuracy first falls 10 points below clean
  accuracy, interpolated between tested levels. Sensitivity to the threshold is to be checked with 5 and 20 points.
- **Seriousness:** how little added signal power a fault needs to cause collapse (Section 7.2). Practical seriousness
  also depends on how often that severity occurs in real hardware, which this study does not measure.
- **Class bias:** differences in errors between activities. It is **not** group fairness: there is no protected
  attribute. These are analogues of the usual criteria, with activities in place of groups:

  | Familiar idea | Class version used here |
  |---|---|
  | Demographic parity | change of each activity's predicted share from its share on clean input |
  | Equality of opportunity | spread of recall (TPR) between activities |
  | Equality of odds | spread of recall and of false positive rate between activities |

  A predicted share depends on which activities were performed, so it is always compared with the clean-input share on
  the same windows.
- **Unfiltered (raw) signal:** no low-pass, smoothing, gravity separation or resampling filter before the model.
  Normalisation with training-set statistics is kept. *This is an assumption to confirm.*

## 4. Research questions

1. **Collapse.** At what severity does accuracy collapse for noise, drift, spikes and missing samples?
2. **Seriousness.** At equal added signal power, which faults are most harmful, and does the order hold across
   datasets, models and training regimes?
3. **Class bias.** After collapse, do predictions drift towards particular activities, and are some activities lost
   much earlier than others?
4. **Raw versus filtered.** Compared with feeding the unfiltered signal to the model, which faults does filtering
   help, and which does it leave unchanged or worsen?
5. **Defence.** Does fault-augmented training delay collapse and reduce class bias, or move the bias to another class?

6. **Why that activity?** What does the favoured class have that the others do not, and why do predictions collapse
   onto it? (Hypotheses and tests in Section 7.4.)

7. **Is it a deep learning problem?** Do collapse points, fault ranking and favoured classes also appear in a
   non-deep model? A forest differs from the networks in both its features and its classifier, so a difference does not
   say which of the two caused it.

   Earlier evidence from this repository (UCI-HAR, severe level, small CNN, window-level corruption, README table):
   Random Forest vs CNN accuracy was 22.0 vs 56.8 (noise), 39.2 vs 50.6 (drift), 74.9 vs 72.9 (spikes) and 88.3 vs 87.5
   (missing). So collapse is not specific to deep models there.

Not included for now: whether label-free scores can warn before collapse (see `predictions_breakdown.md`). It can
become a further question once the recalibrated rerun exists.

## 5. Expectations (informed by Section 7, not blind)

- E1. For clean-trained models, drift is more harmful than noise, and noise than spikes, at equal added power.
- E2. Under strong faults, errors concentrate in a few activities, which differ by dataset, fault and training regime.
- E3. Augmentation delays collapse but does not remove class bias at extreme severity.
- E4. Filtering helps most where its assumption matches the fault and can be useless or harmful otherwise (as found
  in the earlier filtering study of this repository).

What would count against them: a different ranking on unfiltered data; errors that stay spread across classes after
collapse; filtering that helps all faults alike.

## 6. Method

**Faults** (nine severities each, applied to stitched continuous recordings, before any filtering or normalisation):

| Fault | Levels, mild to extreme |
|---|---|
| Gaussian noise (SNR, dB) | 30, 20, 15, 10, 5, 2.5, 0, -2.5, -5 |
| Baseline drift (amplitude) | 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4 |
| Spikes (rate, magnitude) | (0.001,2), (0.002,2), (0.005,3), (0.01,3), (0.02,4), (0.03,4), (0.05,5), (0.08,5), (0.12,6) |
| Missing samples (share, zero-filled) | 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6 |

Severities are in units of the normalised channel. The current code adds faults **after** normalisation, so applying
them to the unfiltered signal first requires a scale defined from training-set channel statistics.

**Data.**

| Dataset | What the current loaders feed in | Plan |
|---|---|---|
| WISDM v1.1 | phone accelerometer close to raw (timestamp glitches removed) | first |
| PAMAP2 | gaps interpolated, then low-pass filtered while downsampling 100 to 50 Hz | first, kept at 100 Hz |
| UCI-HAR | inertial signals already filtered by the dataset authors | not raw; comparison only |
| MotionSense | Apple sensor-fused motion output | not raw; separate raw recordings believed to exist, unchecked |

Subject-separate training, validation and test sets; everything is chosen on validation subjects only.

**Models.** Three deep backbones, so that a fault ranking is not a property of one network: 1D ResNet, InceptionTime
(Ismail Fawaz et al. 2020; one network per seed, not the paper's ensemble of five) and DeepConvLSTM (Ordonez & Roggen
2016). Architectures follow the papers; the training budget is shared and our own. The small CNN is optional.
**Non-deep reference:** Random Forest (300 trees) on hand-crafted time and frequency features, same data and
faults. Its augmented regime stacks four corrupted copies of the training set, so it sees less variety than the networks,
which draw a new corruption every epoch. It has no embeddings, so only the confidence scores apply to it. The preliminary evidence below uses only the ResNet.

**Factors.** Input: unfiltered or filtered (filters already in `kalmanhar`). Training: clean or fault-augmented.

**Measures.** Breakdown point per fault; balanced accuracy; per-activity recall and false positive rate; predicted
share of each activity. Reported per seed and averaged, with subjects as the unit of uncertainty.

## 7. Preliminary evidence

From `results_kaggle/chain/breakdown/results_breakdown/` (1D ResNet; UCI-HAR 5 seeds, MotionSense and WISDM 3,
**PAMAP2 1**). These inputs are **not** all unfiltered (table above).

### 7.1 Collapse points (clean training)

| Dataset | Drift (amplitude) | Noise (SNR) | Spikes (rate) | Missing (share) |
|---|---|---|---|---|
| MotionSense | 0.34 | 7.0 dB | 2.1% | 34% |
| UCI-HAR | 0.69 | 2.0 dB | 4.1% | 30% |
| WISDM | 0.73 | 5.2 dB | 3.0% | 29% |
| PAMAP2 | 0.67 | -0.7 dB | 4.9% | 38% |

Spike magnitude rises with the rate (4 to 5 at these points). Values are interpolated between tested levels from the
mean breakdown position in `analysis/breakpoints.csv`.

### 7.2 Same collapse points as signal-to-fault power ratio (dB; higher = more harmful)

Approximation assuming unit signal power per normalised channel: noise as given; drift `-20 log10(a / sqrt(2))`;
spikes `-10 log10(rate * magnitude^2)`. Missing samples depend on the signal and are not converted.

| Dataset | Clean: drift / noise / spikes | Augmented: drift / noise / spikes |
|---|---|---|
| MotionSense | 12.4 / 7.0 / 4.7 | 1.7 / -1.2 / -1.6 |
| UCI-HAR | 6.2 / 2.0 / 0.7 | 0.9 / -2.9 / -2.9 |
| WISDM | 5.7 / 5.2 / 3.2 | -0.3 / 2.1 / -2.7 |
| PAMAP2 | 6.6 / -0.7 / -0.8 | 3.3 / -3.3 / -3.5 |

With clean training the order drift, noise, spikes holds on all four (narrowly for drift/noise on WISDM; a tie for
noise/spikes on PAMAP2). With augmentation it does **not** hold on WISDM, where noise ranks above drift. On the other
three datasets drift stays first, with noise and spikes nearly tied.

### 7.3 Class bias (clean training, share of all test windows given one label)

| Dataset | Fault, level | Most predicted (share; share on clean input) |
|---|---|---|
| WISDM | noise, 9 | jogging (100%; 28%) |
| MotionSense | drift, 9 | jogging (95%; 10%) |
| PAMAP2 | drift, 9 | running (71%; 4%) |
| UCI-HAR | drift, 9 | walking downstairs (54%; 14%) |
| UCI-HAR | noise, 9 | walking (50%; 18%) |
| MotionSense | noise, 5 | downstairs (32%; 15%) |

With augmented training, balanced accuracy at level 5 improved or held. At level 9 the concentration often remained or
moved (MotionSense drift: 95% jogging became 65% upstairs). These are averages over seeds; the favoured class may
differ between seeds. False positive rates were not computed. The script that produced this table is not yet in the
repository.

### 7.4 Why a particular class? First look (hypothesis)

Spread (standard deviation of the normalised signal) separates the classes: jogging is widest on MotionSense (1.44,
walking and stairs 0.72-0.83) and WISDM (1.10, others up to 0.65); walking downstairs is widest on UCI-HAR (1.20);
still activities are 0.01-0.07.

At level 9 (ResNet, clean training; UCI-HAR, MotionSense, WISDM):
- noise, drift and spikes: the most predicted class was a moving activity in every run, never sitting or standing;
- missing samples: often standing on UCI-HAR and MotionSense; stairs or walking on WISDM;
- training frequency does not explain it (MotionSense jogging: 9% of training windows).

Assigning each corrupted window to the clean class nearest in simple statistics (spread, mean, spectral centroid)
matches the ResNet's favoured class in some cases (MotionSense spikes, UCI-HAR noise in 4 of 5 seeds) and not in
others (MotionSense noise and drift, WISDM noise). So the change in the signal explains part of it; the model's
decision boundaries matter too, and on UCI-HAR the favoured class differs between seeds. These numbers come from a
temporary script that is not in the repository.

**H.** Faults that add movement push windows into the regions the model assigns to vigorous activities; faults that
remove signal push them towards still ones.

Tests (need saved checkpoints, which the next run produces):
1. feed pure noise or pure drift, with no activity, and record the predicted class;
2. rescale corrupted windows to their original spread: if the favoured class disappears, amplitude caused it;
3. change one property of clean windows at a time (amplitude, then frequency content) and record when predictions flip.

## 7.5 Second run (2026-12-02): four models

`results_kaggle/chain/stress/` (3 seeds; forest on PAMAP2: 2). Same partly processed inputs as the first run, so **not**
the unfiltered-signal question. Equal-power conversion as in 7.2.

**Expectations against results.**
- E1 (drift > noise > spikes) is **not general**. Clean-trained deep models: drift worst on UCI-HAR, MotionSense and
  PAMAP2 (all three models), noise worst on WISDM (all three). Clean-trained Random Forest: noise worst on all four.
- Question 7: the forest reaches the collapse point at milder noise, drift and spikes than every deep model on all four
  datasets (clean training); mixed for missing samples. Collapse is not specific to deep learning. Each model's collapse
  is measured from its own clean accuracy.
- Section 7.4's "never a still activity" is **false**: e.g. lying under noise on PAMAP2, sitting with the forest on
  MotionSense.
- WISDM under noise: all four models, every seed, predict jogging for all windows.

Clean accuracy (%, clean training; MotionSense / PAMAP2 / UCI-HAR / WISDM): ResNet 87/62/91/82, InceptionTime
90/62/91/78, DeepConvLSTM 92/71/89/78, forest 97/90/91/77. The deep models are weak on PAMAP2; cause not established.

**Alarms** still exceed the 5% target on clean batches (means 15-32% by score); not to be reported.

Later the same day, `analysis/stress_summary.py` recomputed these with the median over seeds, added absolute
accuracies and a 5/20-point threshold check, and found that much of the deep models' PAMAP2 weakness comes from the
left-handed test subject 108 (38-60% against 68-81% on the other two; forest 92%). The draft is `report/paper_stress/`.

## 7.6 Why that class: tests from the saved checkpoints

`analysis/why_class.py`; deep models, clean training, level 9; UCI-HAR, MotionSense, WISDM (9 model-seed runs each).
- **Fault alone** (no activity in the input) gives the same favoured class as the corrupted data in several cases
  (share of that class, fault alone against with data): WISDM noise jogging 100% (100%), drift 58% (70%), spikes 92%
  (98%); MotionSense drift jogging 65% (68%); UCI-HAR drift walking downstairs 36% (38%). Not always (MotionSense
  noise and spikes, UCI-HAR spikes).
- **Amplitude alone** (clean windows times a constant): x4 moves WISDM to jogging (92% of windows) and MotionSense to
  jogging (49%); x0.1 moves everything to still classes.
- Corrected 2026-12-03: earlier shares here averaged each run's top class, whichever class that was.
- **Restoring each window's clean mean and spread** raises accuracy (e.g. UCI-HAR noise 48 to 81%), but a control with
  pure noise given the same statistics already scores 47% (WISDM), 64% (UCI-HAR), 69% (MotionSense). Those statistics
  carry class information, so this test **does not** show that amplitude caused the collapse.

Reading: under extreme faults the models largely respond to the fault itself, and large amplitude pulls towards vigorous
classes on WISDM and MotionSense. Frequency content has not been varied; the forest and PAMAP2 were not tested.

## 8. Contribution (intended)

A practical ranking of sensor faults for activity classifiers that shows both when a model breaks and what it wrongly
reports when it does, on unfiltered signals, with and without the usual defences.

## 9. Limitations

- Synthetic faults, one at a time. No claim about how often each severity occurs in real sensors; that needs
  datasheets or published measurements.
- The ranking by added power depends on the fault models used here.
- Few test subjects (PAMAP2: three).
- "Collapse" depends on the 10-point definition.
- Per-class robustness differences have been studied elsewhere (from memory, mainly on images). A literature search
  is needed before any novelty claim.

## 10. Plan and open decisions

1. Confirm the focus with the instructor (ELEC872 report due 15 December 2026).
2. Confirm the meaning of "raw" (Section 3).
3. Add unfiltered loaders for WISDM and PAMAP2; add faults before normalisation. PAMAP2 at 100 Hz needs a window
   length decision.
4. Add the class-bias analysis and the three tests of Section 7.4 to `analysis/`.
5. Run on Kaggle, one notebook per dataset.
6. Search the literature on sensor-fault severity and per-class robustness.
