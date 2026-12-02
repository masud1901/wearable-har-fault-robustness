# Results summary (generated)

Accuracy numbers are subject-averaged over the held-out test subjects, mean over seeds; '*' / CIs are 95% bootstrap intervals over subjects. Corruptions are synthetic stress tests.

## Main grid: accuracy (%) at the severe level and clean

```
Unnamed: 0      Unnamed: 1  clean  awgn_L3  drift_L3  spikes_L3  dropout_L3
        rf            none   77.0     34.4      37.8       61.8        52.7
        rf     butterworth   75.1     37.7      37.2       64.7        51.4
        rf    kalman_fixed   76.5     35.8      36.5       65.7        50.3
        rf kalman_adaptive   75.5     45.5      36.0       69.9        55.9
        rf         wavelet   75.6     41.0      37.1       63.7        53.1
        rf        highpass   73.8     34.6      68.8       58.3        53.3
        rf        bandpass   71.4     38.9      67.8       59.6        50.9
        rf         detrend   77.6     34.4      64.3       60.5        51.9
        rf        baseline   75.0     34.5      62.6       65.9        53.6
        rf          hampel   78.8     34.3      36.6       77.6        55.5
        rf     interpolate   77.0     34.4      37.8       61.8        63.0
        rf       dsp_chain   73.7     35.9      69.9       73.8        60.3
        rf     kalman_bias   73.6     38.4      36.4       69.5        57.2
        rf       kalman_cv   74.8     39.6      37.9       69.6        54.1
        rf      kalman_gap   74.9     45.6      36.1       69.9        63.2
        rf      kalman_rts   77.2     34.5      37.4       67.7        62.2
       cnn            none   81.1     35.4      52.5       68.7        65.7
       cnn     butterworth   77.6     43.6      48.5       70.6        62.2
       cnn    kalman_fixed   78.1     38.5      47.6       68.7        61.6
       cnn kalman_adaptive   76.2     46.5      38.7       74.0        67.2
       cnn         wavelet   76.8     48.4      46.5       66.9        65.5
       cnn        highpass   75.8     34.5      70.5       64.1        61.0
       cnn        bandpass   74.8     41.3      72.3       67.6        60.4
       cnn         detrend   80.4     35.4      62.3       67.0        66.3
       cnn        baseline   81.0     39.0      69.0       68.5        64.8
       cnn          hampel   80.1     36.1      48.4       80.6        60.7
       cnn     interpolate   80.2     35.7      53.1       69.3        67.5
       cnn       dsp_chain   72.6     37.5      70.1       72.8        61.0
       cnn     kalman_bias   70.5     32.7      60.6       66.5        60.5
       cnn       kalman_cv   78.6     46.1      53.3       67.0        55.9
       cnn      kalman_gap   75.3     47.2      42.8       73.3        67.5
       cnn      kalman_rts   79.9     36.0      50.8       74.7        64.3
  cnn_lstm            none   78.6     38.6      55.0       66.4        61.7
  cnn_lstm     butterworth   75.9     44.1      52.3       65.3        58.1
  cnn_lstm    kalman_fixed   80.4     37.5      46.9       67.2        58.8
  cnn_lstm kalman_adaptive   75.7     45.7      42.5       71.6        63.6
  cnn_lstm         wavelet   78.6     45.2      48.7       66.3        61.0
  cnn_lstm        highpass   74.9     35.2      70.5       61.8        55.7
  cnn_lstm        bandpass   73.0     38.8      70.6       59.8        55.1
  cnn_lstm         detrend   79.4     36.0      65.4       65.6        63.2
  cnn_lstm        baseline   75.2     38.2      63.3       64.8        57.0
  cnn_lstm          hampel   79.7     35.1      51.1       79.7        57.4
  cnn_lstm     interpolate   77.9     36.0      52.6       65.3        62.5
  cnn_lstm       dsp_chain   75.5     37.7      73.0       75.3        61.1
  cnn_lstm     kalman_bias   68.5     30.3      60.3       64.0        51.8
  cnn_lstm       kalman_cv   77.7     46.0      53.5       68.2        56.2
  cnn_lstm      kalman_gap   75.3     39.9      41.5       71.0        60.4
  cnn_lstm      kalman_rts   79.8     35.7      53.7       71.9        62.9
```


## Main grid: paired change vs no preprocessing

266 of 585 comparisons significant (helps 85, hurts 181).

Mean change (accuracy points) by preprocessing and corruption, averaged over models and severities:

```
corruption       awgn  drift  dropout  spikes
prep                                         
bandpass         -1.4    7.3     -6.9    -5.2
baseline         -0.5    8.2     -1.9    -0.8
butterworth       2.9   -2.6     -2.6    -1.0
detrend          -0.5    9.0     -0.1    -0.4
dsp_chain        -3.0    8.1     -2.1     0.3
hampel           -0.8   -1.5     -0.9     5.7
highpass         -3.8    7.9     -5.4    -4.6
interpolate      -0.7   -0.1      1.9    -0.3
kalman_adaptive   1.5   -6.1     -0.7     0.3
kalman_bias      -7.9   -4.1     -6.0    -4.9
kalman_cv         2.8   -0.7     -3.6    -0.5
kalman_fixed      1.2   -3.8     -2.3     0.3
kalman_gap        0.6   -6.1     -0.1    -0.2
kalman_rts       -0.4   -0.5      1.5     2.0
wavelet           4.8   -3.3     -1.3    -1.2
```

Clean-data effect (points):

```
   model            prep  delta  significant
     cnn        bandpass  -6.30         True
     cnn        baseline  -0.11        False
     cnn     butterworth  -3.59        False
     cnn         detrend  -0.74        False
     cnn       dsp_chain  -8.52         True
     cnn          hampel  -1.03        False
     cnn        highpass  -5.37         True
     cnn     interpolate  -0.90        False
     cnn kalman_adaptive  -4.94         True
     cnn     kalman_bias -10.67         True
     cnn       kalman_cv  -2.53         True
     cnn    kalman_fixed  -3.01         True
     cnn      kalman_gap  -5.82         True
     cnn      kalman_rts  -1.25         True
     cnn         wavelet  -4.37         True
cnn_lstm        bandpass  -5.59         True
cnn_lstm        baseline  -3.36         True
cnn_lstm     butterworth  -2.71        False
cnn_lstm         detrend   0.84        False
cnn_lstm       dsp_chain  -3.09        False
cnn_lstm          hampel   1.11        False
cnn_lstm        highpass  -3.66        False
cnn_lstm     interpolate  -0.66        False
cnn_lstm kalman_adaptive  -2.88        False
cnn_lstm     kalman_bias -10.05         True
cnn_lstm       kalman_cv  -0.90        False
cnn_lstm    kalman_fixed   1.86        False
cnn_lstm      kalman_gap  -3.32        False
cnn_lstm      kalman_rts   1.20        False
cnn_lstm         wavelet   0.04        False
      rf        bandpass  -5.57         True
      rf        baseline  -2.03        False
      rf     butterworth  -1.89        False
      rf         detrend   0.60        False
      rf       dsp_chain  -3.31        False
      rf          hampel   1.81        False
      rf        highpass  -3.22        False
      rf     interpolate   0.00        False
      rf kalman_adaptive  -1.54        False
      rf     kalman_bias  -3.44        False
      rf       kalman_cv  -2.25         True
      rf    kalman_fixed  -0.57        False
      rf      kalman_gap  -2.14        False
      rf      kalman_rts   0.19        False
      rf         wavelet  -1.45        False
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
 "highpass": {
  "cutoff": 0.3
 },
 "bandpass": {
  "low": 0.5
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
  "n_sigmas": 3.0
 },
 "kalman_bias": {
  "q_d": 0.01,
  "keep_mean": false
 },
 "kalman_cv": {
  "q": 1.0,
  "alpha": 1.0
 },
 "kalman_gap": {
  "q": 0.5,
  "alpha": 1.0
 },
 "kalman_rts": {
  "q": 2.0,
  "alpha": 0.25
 }
}
```
