# Results summary (generated)

Accuracy numbers are subject-averaged over the held-out test subjects, mean over seeds; '*' / CIs are 95% bootstrap intervals over subjects. Corruptions are synthetic stress tests.

## Main grid: accuracy (%) at the severe level and clean

```
Unnamed: 0 Unnamed: 1  clean  awgn_L3  drift_L3  spikes_L3  dropout_L3
        rf       none   91.1     21.9      39.3       74.4        86.4
        rf kalman_rts   90.8     71.1      36.3       89.8        88.4
       cnn       none   91.2     56.1      51.7       72.4        85.2
       cnn kalman_rts   90.8     86.5      48.5       90.5        87.2
  cnn_lstm       none   89.9     47.4      47.2       63.5        82.7
  cnn_lstm kalman_rts   89.8     85.0      44.6       89.6        83.6
```


## Main grid: paired change vs no preprocessing

15 of 39 comparisons significant (helps 10, hurts 5).

Mean change (accuracy points) by preprocessing and corruption, averaged over models and severities:

```
corruption  awgn  drift  dropout  spikes
prep                                    
kalman_rts  20.8   -1.7      0.3     6.8
```

Clean-data effect (points):

```
   model       prep  delta  significant
     cnn kalman_rts  -0.50        False
cnn_lstm kalman_rts  -0.11        False
      rf kalman_rts  -0.28        False
```


## Feature-space Kalman: change vs the plain CNN (severe level, points)

(not available: table_delta_severe.csv missing)


## Feature-space Kalman: change after subtracting each variant's clean-data change

(not available: table_context_controlled_severe.csv missing)


## Training-free smoothing controls: change vs their own baseline

(not available: control_delta_vs_own_baseline.csv missing)


## Post-pool Kalman minus training-free controls

(not available: control_head_to_head.csv missing)


## Noise-aware training: absolute accuracy (%)

(not available: noiseaware_accuracy.csv missing)


## Best-pipeline search: candidates ranked by validation score

(not available: criteria_table.csv missing)


## Best Kalman-family minus best non-Kalman candidate (validation-selected)

(not available: best_vs_nonkalman.csv missing)


## Literature comparison

(not available: table_literature.csv missing)


## Tuned preprocessing parameters (validation subjects only)

```
{
 "butterworth": {
  "cutoff": 5.0
 },
 "kalman_fixed": {
  "q": 0.5,
  "r": 2.0
 },
 "kalman_adaptive": {
  "q": 0.2,
  "alpha": 1.0
 },
 "wavelet": {
  "level": 2,
  "thr_scale": 0.5
 },
 "kalman_rts": {
  "q": 0.2,
  "alpha": 1.0
 }
}
```
