# Results summary (generated)

Accuracy numbers are subject-averaged over the held-out test subjects, mean over seeds; '*' / CIs are 95% bootstrap intervals over subjects. Corruptions are synthetic stress tests.

## Main grid: accuracy (%) at the severe level and clean

```
Unnamed: 0      Unnamed: 1  clean  awgn_L3  drift_L3  spikes_L3  dropout_L3
        rf            none   91.1     21.9      39.3       74.4        86.4
        rf     butterworth   91.3     59.5      36.6       88.4        84.9
        rf    kalman_fixed   91.0     54.6      35.6       85.2        86.1
        rf kalman_adaptive   91.0     56.9      37.3       90.1        86.4
        rf         wavelet   91.3     58.2      39.1       74.9        86.4
        rf        highpass   81.8     17.2      70.6       40.4        72.0
        rf        bandpass   84.7     36.5      50.1       62.3        71.2
        rf         detrend   91.1     21.0      69.2       72.7        85.5
        rf        baseline   92.0     17.1      80.9       72.7        84.3
        rf          hampel   91.4     26.7      37.2       91.5        85.9
        rf     interpolate   91.1     21.9      39.3       74.4        87.4
        rf       dsp_chain   85.5     36.0      49.8       85.1        78.8
        rf     kalman_bias   91.2     65.7      37.2       90.4        85.1
        rf       kalman_cv   89.7     45.2      32.2       86.9        71.6
        rf      kalman_gap   91.1     57.1      37.4       90.1        87.7
        rf      kalman_rts   91.1     57.1      37.4       90.1        87.7
       cnn            none   91.1     55.7      51.9       71.7        84.9
       cnn     butterworth   90.8     81.6      50.6       90.0        85.0
       cnn    kalman_fixed   91.4     69.3      46.9       87.7        87.3
       cnn kalman_adaptive   91.2     79.2      45.9       90.6        84.7
       cnn         wavelet   90.8     76.7      49.6       74.2        86.5
       cnn        highpass   82.1     36.3      74.1       54.5        64.9
       cnn        bandpass   85.1     50.9      57.9       60.7        59.9
       cnn         detrend   90.5     54.9      69.9       69.9        84.9
       cnn        baseline   91.0     55.5      70.2       70.5        85.3
       cnn          hampel   91.1     58.7      50.0       91.0        86.3
       cnn     interpolate   91.0     54.7      52.5       70.7        87.7
       cnn       dsp_chain   82.9     46.8      56.2       82.0        72.0
       cnn     kalman_bias   89.7     84.7      47.4       88.9        83.2
       cnn       kalman_cv   88.3     81.5      56.8       73.1        69.9
       cnn      kalman_gap   90.5     79.8      46.8       90.0        85.9
       cnn      kalman_rts   90.9     78.8      46.3       90.4        86.1
  cnn_lstm            none   90.1     50.0      47.2       66.6        82.0
  cnn_lstm     butterworth   89.6     76.6      44.2       87.8        80.6
  cnn_lstm    kalman_fixed   89.8     63.6      43.2       83.2        82.9
  cnn_lstm kalman_adaptive   89.7     72.8      46.3       89.3        80.1
  cnn_lstm         wavelet   90.4     67.3      46.2       63.3        83.1
  cnn_lstm        highpass   65.3     33.7      65.0       44.3        54.4
  cnn_lstm        bandpass   65.8     47.4      61.0       61.0        56.8
  cnn_lstm         detrend   89.7     50.0      65.1       61.6        84.1
  cnn_lstm        baseline   89.6     48.8      67.3       62.6        83.2
  cnn_lstm          hampel   89.5     55.4      45.3       89.5        81.2
  cnn_lstm     interpolate   89.6     50.3      45.7       62.2        84.4
  cnn_lstm       dsp_chain   65.3     45.7      59.0       65.2        61.6
  cnn_lstm     kalman_bias   89.3     79.5      47.2       88.5        81.2
  cnn_lstm       kalman_cv   86.6     70.6      52.2       73.2        69.8
  cnn_lstm      kalman_gap   88.8     70.5      44.1       88.5        82.0
  cnn_lstm      kalman_rts   90.0     73.0      44.1       89.6        83.0
```


## Main grid: paired change vs no preprocessing

325 of 585 comparisons significant (helps 121, hurts 204).

Mean change (accuracy points) by preprocessing and corruption, averaged over models and severities:

```
corruption       awgn  drift  dropout  spikes
prep                                         
bandpass        -10.0   -8.8    -21.0   -15.2
baseline         -3.9   12.6     -0.7    -1.0
butterworth      17.7   -1.5     -0.4     6.0
detrend          -1.6   10.5     -0.1    -1.4
dsp_chain       -10.9   -9.1    -13.6    -6.0
hampel            2.4   -1.1      0.1     6.9
highpass        -21.9    2.8    -21.7   -22.5
interpolate      -0.8   -0.2      0.7    -0.8
kalman_adaptive  14.7   -1.6     -0.3     6.6
kalman_bias      17.9   -1.1     -1.0     6.0
kalman_cv        12.5   -0.8     -8.2    -0.4
kalman_fixed     12.3   -2.6      0.5     5.0
kalman_gap       13.7   -2.1     -0.3     6.1
kalman_rts       14.4   -1.9      0.2     6.7
wavelet          15.8   -0.7      0.6     0.0
```

Clean-data effect (points):

```
   model            prep  delta  significant
     cnn        bandpass  -5.98         True
     cnn        baseline  -0.14        False
     cnn     butterworth  -0.36        False
     cnn         detrend  -0.66        False
     cnn       dsp_chain  -8.24         True
     cnn          hampel  -0.00        False
     cnn        highpass  -9.00         True
     cnn     interpolate  -0.08        False
     cnn kalman_adaptive   0.08        False
     cnn     kalman_bias  -1.44        False
     cnn       kalman_cv  -2.86         True
     cnn    kalman_fixed   0.29        False
     cnn      kalman_gap  -0.63        False
     cnn      kalman_rts  -0.22        False
     cnn         wavelet  -0.36        False
cnn_lstm        bandpass -24.22         True
cnn_lstm        baseline  -0.40        False
cnn_lstm     butterworth  -0.48        False
cnn_lstm         detrend  -0.35        False
cnn_lstm       dsp_chain -24.71         True
cnn_lstm          hampel  -0.51        False
cnn_lstm        highpass -24.76         True
cnn_lstm     interpolate  -0.44        False
cnn_lstm kalman_adaptive  -0.37        False
cnn_lstm     kalman_bias  -0.75        False
cnn_lstm       kalman_cv  -3.50         True
cnn_lstm    kalman_fixed  -0.27        False
cnn_lstm      kalman_gap  -1.21         True
cnn_lstm      kalman_rts  -0.05        False
cnn_lstm         wavelet   0.33        False
      rf        bandpass  -6.44         True
      rf        baseline   0.89        False
      rf     butterworth   0.13        False
      rf         detrend  -0.06        False
      rf       dsp_chain  -5.59         True
      rf          hampel   0.24        False
      rf        highpass  -9.31         True
      rf     interpolate   0.00        False
      rf kalman_adaptive  -0.12        False
      rf     kalman_bias   0.08        False
      rf       kalman_cv  -1.44         True
      rf    kalman_fixed  -0.16        False
      rf      kalman_gap  -0.06        False
      rf      kalman_rts  -0.06        False
      rf         wavelet   0.16        False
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
 "highpass": {
  "cutoff": 1.0
 },
 "bandpass": {
  "low": 0.3
 },
 "detrend": {
  "order": 2,
  "keep_mean": true
 },
 "baseline": {
  "size": 65,
  "keep_mean": true
 },
 "hampel": {
  "k": 2,
  "n_sigmas": 2.0
 },
 "kalman_bias": {
  "q_d": 0.0001,
  "keep_mean": true
 },
 "kalman_cv": {
  "q": 0.01,
  "alpha": 1.0
 },
 "kalman_gap": {
  "q": 0.2,
  "alpha": 1.0
 },
 "kalman_rts": {
  "q": 0.2,
  "alpha": 1.0
 }
}
```
