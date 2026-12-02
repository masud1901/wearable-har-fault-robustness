# Results summary (generated)

Accuracy numbers are subject-averaged over the held-out test subjects, mean over seeds; '*' / CIs are 95% bootstrap intervals over subjects. Corruptions are synthetic stress tests.

## Main grid: accuracy (%) at the severe level and clean

```
Unnamed: 0 Unnamed: 1  clean  awgn_L3  drift_L3  spikes_L3  dropout_L3
        rf       none   77.0     34.4      37.8       61.8        52.7
        rf kalman_rts   75.8     44.8      36.3       63.4        65.2
       cnn       none   80.8     35.4      52.0       69.1        65.1
       cnn kalman_rts   78.0     47.0      42.1       70.6        66.5
  cnn_lstm       none   76.7     35.6      49.6       63.3        57.1
  cnn_lstm kalman_rts   77.8     45.1      46.6       69.4        65.7
```


## Main grid: paired change vs no preprocessing

16 of 39 comparisons significant (helps 6, hurts 10).

Mean change (accuracy points) by preprocessing and corruption, averaged over models and severities:

```
corruption  awgn  drift  dropout  spikes
prep                                    
kalman_rts   3.2   -3.2      3.3     0.1
```

Clean-data effect (points):

```
   model       prep  delta  significant
     cnn kalman_rts  -2.74         True
cnn_lstm kalman_rts   1.12        False
      rf kalman_rts  -1.26        False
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
  "cutoff": 6.4
 },
 "kalman_fixed": {
  "q": 0.5,
  "r": 0.5
 },
 "kalman_adaptive": {
  "q": 0.5,
  "alpha": 1.0
 },
 "wavelet": {
  "level": 1,
  "thr_scale": 1.0
 },
 "kalman_rts": {
  "q": 2.0,
  "alpha": 1.0
 }
}
```
