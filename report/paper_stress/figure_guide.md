# How to read the figures and tables

A guide to `main.tex` in this folder, as of 3 December 2026. Numbering follows the order in the paper; check it
against the compiled PDF.

## Words you need first

| Word | Meaning |
|---|---|
| **Window** | A short slice of the sensor signal (about 2.5 to 3 seconds). The model labels one window at a time. |
| **Fault** | Damage we add on purpose: noise, drift, spikes or missing samples. |
| **Severity level** | How strong the fault is, from 1 (mild) to 9 (extreme). "Clean" means no fault. |
| **Accuracy** | Share of windows labelled correctly. |
| **Recall** | For one activity: of the windows that really are that activity, the share the model found. |
| **Precision** | For one activity: of the windows the model gave that label, the share that were right. |
| **F1** | One score per activity that is high only if recall and precision are both high. |
| **Macro F1** | F1 averaged over activities, so each activity counts equally. **The paper's main score.** |
| **Confidence** | How sure the model says it is: the probability it gives its chosen label. Uses no true labels. |
| **Collapse point** | The first severity where macro F1 is 10 points below the model's own clean value. |
| **Clean / augmented training** | Trained on undamaged data / on data with the same kinds of fault added. |
| **Seed** | One repeat of training with a different random start. |

**Models:** ResNet, InceptionTime (Incept.) and DeepConvLSTM (DCLSTM) are deep networks. Random Forest (RF) is a
simpler method that uses hand-calculated statistics of each window.

## The models: what is inside them

Every model gets one **window** (a table of *time steps × sensor channels*) and returns one activity label.
Details below are taken from the code (`kalmanhar/small_models.py`, `kalmanhar/features.py`).

| Dataset | Window | Seconds | Channels | Activities |
|---|---|---|---|---|
| UCI-HAR | 128 steps at 50 Hz | 2.56 | 9 | 6 |
| MotionSense | 128 steps at 50 Hz | 2.56 | 9 | 6 |
| WISDM | 64 steps at 20 Hz | 3.2 | 3 | 6 |
| PAMAP2 | 128 steps at 50 Hz | 2.56 | 18 | 12 |

A **convolution** slides a small filter along time and responds to a short pattern (a step, a jolt). An **LSTM** reads
the sequence in order and keeps a memory of what came before.

### 1-D ResNet (about 3.85 million parameters)

```
window
 -> convolution, filter length 7, 64 channels
 -> 4 stages of 2 blocks each (64, 128, 256, 512 channels; time halved at stages 2 to 4)
      block = convolution(3) -> convolution(3), with the input added back (skip connection)
 -> average over time
 -> linear layer -> one score per activity
```

The skip connection lets a deep network train reliably. This is the ResNet-18 layout, made one-dimensional.

### InceptionTime (about 0.49 million)

```
window
 -> 6 inception modules in a row, with a skip connection around every 3
      module = four paths side by side: filters of length 40, 20 and 10, and a max-pool path
 -> average over time
 -> linear layer
```

Looking with long and short filters at once captures both slow and fast movement. The original method averages five
networks; **we use one**.

### DeepConvLSTM (0.36 to 0.85 million, depending on the number of channels)

```
window
 -> 4 convolutions along time (filter length 5, 64 maps), applied to each sensor channel with shared weights
 -> 2 LSTM layers, 128 units each (dropout 0.5)
 -> take the last time step
 -> linear layer
```

It is the only one of the three that explicitly models the order of events over the whole window.

### Random Forest (300 trees)

It does not see the raw signal. We first compute numbers that describe the window, then 300 decision trees vote.

| For each channel (16 numbers) | |
|---|---|
| Size and spread | mean, standard deviation, minimum, maximum, median absolute deviation, interquartile range, energy |
| Shape | skewness, kurtosis, how often the signal crosses its mean |
| Frequency | dominant frequency, share of power in 0-1, 1-3, 3-8 and 8-25 Hz, spectral entropy |

For each group of three channels (one sensor's x, y, z) it adds 4 more: overall magnitude and the three correlations
between axes. Totals: 156 numbers (UCI-HAR, MotionSense), 52 (WISDM), 312 (PAMAP2).

### How they are trained

| Setting | Deep networks | Random Forest |
|---|---|---|
| Method | Adam, cross-entropy loss | 300 trees, no depth limit, other scikit-learn defaults |
| Learning rate | 0.001, constant (no schedule) | not used |
| Epochs | 30 | not used |
| Weight decay | 0.0001 (none for DeepConvLSTM) | not used |
| Batch size | UCI-HAR 128, MotionSense 192, WISDM 256 to 320, PAMAP2 128 | not used |
| Model kept | the epoch with the best validation **accuracy** | no selection |
| Augmented training | new faults drawn every epoch | 4 damaged copies of the training data |

**Augmented training:** each training recording is damaged with probability 0.8, by one fault type, with a random
strength: noise 0 to 15 dB, drift amplitude 0.15 to 1.25, spikes in 0.2 to 2.5% of samples (size 1 to 4), or 5 to 30%
missing.

**Choosing the epoch for augmented models:** accuracy on clean validation data and on a damaged copy are averaged. In
the damaged copy each recording gets one fault in turn: noise 5 dB, drift 0.75, spikes 1% (size 3), or 15% missing.

No model was tuned individually, and these are not the training recipes of the original papers.

---

## Evaluation: how the numbers are produced

### 1. Split by person

No person appears in more than one group, so the model is always tested on people it has never seen.

| Dataset | People | Train | Validation | Test |
|---|---|---|---|---|
| UCI-HAR | 30 | 15 | 6 | 9 |
| MotionSense | 24 | 11 | 5 | 8 |
| WISDM | 36 | 17 | 7 | 12 |
| PAMAP2 | 9 | 4 | 2 | 3 |

The test people are the same for every seed; which people are used for validation changes with the seed.
Each channel is scaled using the mean and spread of the **training** people only.

### 2. Test conditions

Each trained model is tested on **37 versions** of the same test data: clean, plus 4 faults × 9 levels. Faults are
applied one at a time, and every model sees exactly the same damaged data.

### 3. From predictions to one score

```
predictions for one test person  ->  F1 for each activity that person performed
                                 ->  average = that person's macro F1
average over test people         ->  one score for one seed
```

On WISDM not every test person performed all six activities (one performed only two), so people's scores there are
averages over different sets of activities.

### 4. Finding the collapse point

1. Take the model's clean macro F1 and subtract 10 points: that is the threshold.
2. Find the first level at which F1 is at or below it.
3. Estimate the position between that level and the one before (straight-line interpolation).
4. Do this for each seed and report the **median**.

*Made-up example:* clean F1 is 90, so the threshold is 80. Level 4 gives 84 and level 5 gives 76. The threshold is
halfway between, so the collapse point is level 4.5, which is then converted to the fault's own unit.

### 5. Which measure uses what

| Result | Computed from |
|---|---|
| Figs. 3, 4, 5 (F1) and Tables V, VI, VII | macro F1 per test person, then averaged |
| Fig. 5 (confidence) | mean over a person's windows, then averaged over people |
| Fig. 6 (recall) | all test windows pooled; deep networks only |
| Tables VIII and IX (shares) | share of all predictions given to a label |
| Table V (accuracy rows) | share correct per person, then averaged |

### What this evaluation does not tell you

- How often these faults happen in real devices.
- What happens with faults of a kind not seen in augmented training.
- Much certainty about small differences: there are only 3 seeds (2 for the PAMAP2 forest) and 3 to 12 test people.

---

**Order to read the paper's results:** how performance drops (Fig. 3) → when it collapses (Fig. 4, Table VI) →
whether the model notices (Fig. 5) → which activities go first (Fig. 6) → where the answers end up (Tables VIII, IX).

---

## Figures

### Fig. 1: workflow

*No image here: this figure is drawn inside `main.tex`, so see the compiled PDF.*

**Question:** what did we do?
**Read:** left to right through the three boxes (prepare, stress, evaluate), then down to the two kinds of result.
It holds no results.

### Fig. 2: what the faults look like

![what the faults look like](figures/fig_signals.png)

**Question:** what does each fault do to a signal?

- **Columns:** the four faults. **Rows:** mild, moderate, severe.
- **Grey line:** the clean signal. **Coloured line:** the damaged one.
- **Horizontal axis:** time in seconds. **Vertical axis:** signal value in standardised units.

**Read:** go down one column and watch the coloured line move away from the grey one.
**Careful:** each column has its own vertical scale, so do not compare heights between columns.

### Fig. 3: performance against severity

![performance against severity](figures/fig_curves.png)

**Question:** how fast does each model get worse?

- **Rows:** datasets. **Columns:** faults.
- **Horizontal axis:** severity, clean to 9. **Vertical axis:** macro F1 (%).
- **Four lines:** the four models. All are clean-trained.

**Read:** a line that stays flat for longer means the model tolerates more. A sudden drop means it fails abruptly.
**Example:** MotionSense, drift: the forest starts highest (about 96) but has fallen to about 53 by level 3, below
the deep networks.
**Careful:** a level is not the same physical amount for different faults. "Level 5 noise" and "level 5 drift"
cannot be compared directly. Fig. 4 exists to make that comparison.

### Fig. 4: collapse points, before and after augmented training

![collapse points, before and after augmented training](figures/fig_collapse_arrows.png)

**Question:** how strong does a fault have to be to break each model, and does augmented training help?

- **One panel per dataset.** **Rows:** drift, noise, spikes. **Colour and shape:** the model.
- **Horizontal axis:** the fault's power at the collapse point, as a percentage of the signal's power. 10% means a
  fault ten times weaker than the signal; 100% means as strong as the signal. The spacing is logarithmic.
- **Filled marker:** clean training. **Hollow marker:** augmented training.
- **Arrow:** from clean to augmented training. It is **not** increasing severity.
- **Shaded bar:** range over seeds. **Asterisk:** never collapsed, so the true point is at least that far right.

**Read:** **further right is better** (it takes a stronger fault to break the model). An arrow pointing **right is an
improvement**, and a longer arrow is a bigger one.
**Example:** MotionSense, drift, ResNet: clean-trained, it collapses when drift has about 6% of the signal's power;
after augmented training it takes about 86%.
**Careful:** if two bars overlap, do not claim one model is better. Missing samples are not shown because they cannot
be expressed as added power. The conversion assumes each channel has signal power 1.

### Fig. 5: macro F1 and confidence

![macro F1 and confidence](figures/fig_confidence.png)

**Question:** does the model know it is failing?

- **Rows:** datasets. **Columns:** faults.
- **Blue:** average of the three deep networks. **Amber:** Random Forest.
- **Solid line:** macro F1. **Dashed line:** confidence.

**Read:** compare dashed with solid **of the same colour**. A widening gap, with the dashed line on top, means the
model is sure of itself while being wrong.
**Example:** MotionSense, drift, deep networks: F1 falls from 87 to 8 while confidence only moves from 96 to 92.
**Careful:** F1 and confidence are different quantities. Read the gap as a warning sign, not as an exact
calibration error.

### Fig. 6: recall of each activity (heat map)

![recall of each activity (heat map)](figures/fig_recall.png)

**Question:** which activities fail first?

- **Rows of blocks:** datasets. **Columns of blocks:** faults.
- **Inside a block:** each row is an activity, each column a severity level (left is clean).
- **Colour:** recall. Dark blue is near 100%, near white is near 0%.
- **Red line:** where the deep networks' overall macro F1 first counts as collapsed.

**Read:** follow one row from left to right. The sooner it turns pale, the more fragile that activity is.
**Example:** WISDM, noise: standing goes from 98% to 11% by the red line, while jogging stays dark to the end.
**Careful:** high recall at extreme severity can be misleading. Jogging stays dark partly because the model calls
nearly everything jogging (see Table VIII).

---

## Tables

### Table I: datasets

**Read:** one row per dataset. *Train/val/test subj.* is the number of people in each group, *Ch.* the number of sensor
channels, *Samples* the window length, *Hz* the readings per second, *Windows* the number of test windows.
**Why it matters:** PAMAP2 has only 3 test people, so its results are the least certain.

### Table II: the nine severity levels

**Read:** find a level in the left column and read across to get the actual amount of each fault.

- **Noise (dB):** signal-to-noise ratio. **Smaller is stronger.**
- **Drift (amp.):** height of the slow wave. Larger is stronger.
- **Spikes (%, mag.):** share of samples hit, and the typical spike size. Larger is stronger.
- **Missing (%):** share of samples lost. Larger is stronger.

### Table III: the four models

**Read:** one row per model: how it is built and how big it is. See "The models" above for the plain-words version.

### Table IV: training settings

**Read:** the settings needed to repeat the training. See "How they are trained" above.

### Table V: clean performance

**Question:** how good is each model before any damage?
**Read:** four blocks: F1 clean-trained, F1 augmented, accuracy clean-trained, accuracy augmented. Compare along a
row (models) or between blocks (effect of augmented training on undamaged data).
**Example:** on PAMAP2 the forest has F1 89.4 and ResNet 58.5.
**Careful:** all later drops are measured from these starting values, and the starting values differ.

### Table VI: collapse points in physical units

**Question:** exactly how much of each fault breaks each model?
**Read:** the direction changes between columns:

| Column | Which value is **worse** |
|---|---|
| Noise (dB) | **higher** (collapses while the noise is still weak) |
| Drift (amp.) | lower |
| Spikes (%) | lower |
| Missing (%) | lower |

**Example:** UCI-HAR ResNet collapses at 4.1 dB noise, drift amplitude 0.63, 3.2% spikes or 33% missing samples.
**Careful:** do not compare numbers across columns; their units differ.

### Table VII: average macro F1 over all nine levels

**Question:** who actually performs best under damage?
**Read:** compare along a row; **bold** is the best model for that dataset and fault.
**Example:** UCI-HAR noise: forest 49.5 against about 75 to 76 for the deep networks.
**Why both Table VI and VII:** Table VI measures the drop from a model's **own** clean score. Table VII measures the
**absolute** score. A model can collapse early and still score highest, if it started much higher.

### Table VIII: where predictions go at the strongest level

**Question:** when everything is damaged, which activity does the model answer?
**Read:** *Top class* is the label predicted most. Compare *Clean (%)*, how often it was predicted without a fault,
with *Fault (%)*, how often at level 9. *Runs* is how many model and seed runs agree on it.
**Example:** WISDM noise: jogging rises from 28% to 100%, in 12 of 12 runs. That is a strong, consistent bias.
**Careful:** *46%* with *5/12* (UCI-HAR noise) is much weaker: fewer than half the runs agree.
These numbers are shares of **predictions**, not accuracy.

### Table IX: fault with and without the activity

**Question:** is the model reacting to the person or to the fault?

- **Activity + fault:** real recordings with the fault added.
- **Fault alone:** the fault added to an all-zero signal, so there is no activity at all.
- **Each cell:** the label, its share of predictions (%), and in brackets how many of 9 runs have it on top.

**Read:** compare the two columns. Same label and similar numbers suggests the fault alone is driving the answer.
**Example:** WISDM noise: "jogging 100 (9/9)" in both, so the person makes no difference.
**Careful:** on UCI-HAR the shares are only 32 to 38%, so nothing dominates there even when the labels match.

---

## Traps when presenting

1. **"Spikes are harmless" is wrong.** They need the most added power to cause collapse, in these synthetic tests.
2. **Arrows in Fig. 4 are training, not severity:** they go from clean to augmented training.
3. **Higher noise dB means weaker noise.**
4. **Augmented training** was only tested on the kinds of fault it was trained on.
5. **Faults are simulated**, and some datasets were already filtered. Say "in our tests", not "in real sensors".
