# Results summary (generated)

Accuracy numbers are subject-averaged over the held-out test subjects, mean over seeds; '*' / CIs are 95% bootstrap intervals over subjects. Corruptions are synthetic stress tests.

## Main grid: accuracy (%) at the severe level and clean

```
Unnamed: 0 Unnamed: 1  clean  awgn_L3  drift_L3  spikes_L3  dropout_L3
        rf       none   96.6     26.3      20.1       69.8        86.5
        rf kalman_rts   96.7     44.7      16.1       91.5        87.2
       cnn       none   88.1     32.5      28.6       64.1        83.6
       cnn kalman_rts   89.5     77.3      30.2       89.0        82.7
  cnn_lstm       none   90.9     25.1      30.2       55.6        84.9
  cnn_lstm kalman_rts   89.2     56.4      23.4       88.0        80.5
```


## Main grid: paired change vs no preprocessing

24 of 39 comparisons significant (helps 19, hurts 5).

Mean change (accuracy points) by preprocessing and corruption, averaged over models and severities:

```
corruption  awgn  drift  dropout  spikes
prep                                    
kalman_rts  19.1    0.5      0.2    10.3
```

Clean-data effect (points):

```
   model       prep  delta  significant
     cnn kalman_rts   1.44        False
cnn_lstm kalman_rts  -1.66        False
      rf kalman_rts   0.03        False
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
  "cutoff": 16.0
 },
 "kalman_fixed": {
  "q": 0.5,
  "r": 0.1
 },
 "kalman_adaptive": {
  "q": 0.2,
  "alpha": 1.0
 },
 "wavelet": {
  "level": 1,
  "thr_scale": 1.0
 },
 "kalman_rts": {
  "q": 0.2,
  "alpha": 1.0
 }
}
```
