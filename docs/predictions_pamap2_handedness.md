# Pre-registered predictions: a real, unplanned wearable fault (PAMAP2 handedness)

**Status: FROZEN, 2026-11-27.** Written before the experiment below was run. Never edited after the
commit tagged `predictions-handedness`; every prediction is reported as supported or not supported.

## The fault (observed, not designed)

PAMAP2's wrist IMU is worn on the dominant hand (dataset protocol). The subject information table lists
subject 108 as the only left-handed participant. The fixed test subjects are 102, 105 and 108; every
training and validation subject is right-handed. In the extended grid (3 seeds, no preprocessing):

| Test subject | 1D-CNN | CNN-LSTM | Random Forest |
|---|---|---|---|
| 102 | 61.9 | 63.9 | 89.5 |
| 105 | 77.7 | 79.7 | 89.4 |
| 108 (left-handed) | 40.0 | 37.0 | 91.7 |

These numbers were seen before writing this file. The predictions below concern defences that have not
yet been run.

## Defences (1D-CNN, PAMAP2, seeds 0-2, all trained in the same run)

Channel layout: hand, chest and ankle IMUs, each with a 3-axis accelerometer and a 3-axis gyroscope.
Transforms act on physical units: the training normalisation is undone, the transform applied, and the
result normalised again with training statistics.

- **none:** the undefended model, retrained in this run.
- **mag_hand** (matched filter, a physical prior): the hand accelerometer and gyroscope are each replaced
  by their Euclidean norm. The norm is invariant to any rotation or reflection of the sensor, and needs no
  knowledge of how the sensor was mounted. Result: 14 channels.
- **mag_all:** the same for all three IMUs. Result: 6 channels.
- **aug_flip** (augmentation that includes the fault): during training, each hand axis is negated with
  probability 0.5, independently, with the same pattern applied to the accelerometer and the gyroscope of
  a window. This includes reflections.
- **aug_rot** (augmentation that excludes the fault): during training, the hand accelerometer and gyroscope
  are rotated by one random 3D rotation per window (uniform over SO(3)). Proper rotations never produce a
  mirror image.

The best epoch is chosen on validation subjects (all right-handed) for every variant. Accuracy is
seed-averaged per test subject.

## Predictions

Let A(v, s) be the accuracy of variant v on test subject s, and R(v) the mean over subjects 102 and 105
(right-handed).

- **H1 (F4, matched filter covers an unseen fault):** A(mag_hand, 108) >= A(none, 108) + 10.
- **H2 (cost of the prior):** R(mag_hand) >= R(none) - 3.
- **H3 (F8, augmentation that includes the fault):** A(aug_flip, 108) >= A(none, 108) + 10.
- **H4 (F1, augmentation that excludes the fault):** A(aug_rot, 108) < A(none, 108) + 5. Rotations do not
  include reflections, so this augmentation should not cover a mirrored sensor.
- **H5 (the gap closes):** for mag_hand, the gap R(v) - A(v, 108) is at most half that of none.

## What would count against the theory

- H4 failing (rotation augmentation fixes subject 108) means augmentation transferred to a fault outside
  its transformation family. That contradicts F1.
- H1 failing means the physically matched filter did not cover the fault. That contradicts F4.

## Limitation

The left-handed explanation is supported by the documentation and by the per-subject pattern, not by a
controlled experiment. If subject 108 also differs in other ways, the defences may not separate as
predicted for reasons unrelated to handedness.
