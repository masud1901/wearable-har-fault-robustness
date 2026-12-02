# Results summary (generated)

Accuracy numbers are subject-averaged over the held-out test subjects, mean over seeds; '*' / CIs are 95% bootstrap intervals over subjects. Corruptions are synthetic stress tests.

## Main grid: accuracy (%) at the severe level and clean

```
Unnamed: 0      Unnamed: 1  clean  awgn_L3  drift_L3  spikes_L3  dropout_L3
        rf            none   90.2     34.5      30.8       61.4        80.7
        rf     butterworth   86.7     59.0      29.1       77.2        75.4
        rf    kalman_fixed   88.8     55.3      28.2       75.1        76.6
        rf kalman_adaptive   90.3     52.1      29.3       83.3        81.6
        rf         wavelet   90.3     55.3      31.2       60.9        81.1
        rf        highpass   81.8     19.2      67.3       38.1        66.9
        rf        bandpass   76.3     34.8      48.3       52.6        56.4
        rf         detrend   89.6     35.7      50.7       58.4        79.9
        rf        baseline   88.9     29.7      80.1       59.2        78.7
        rf          hampel   90.0     34.8      30.3       89.9        79.6
        rf     interpolate   90.2     34.5      30.8       61.4        84.4
        rf       dsp_chain   77.2     34.4      47.3       76.9        67.7
        rf     kalman_bias   89.1     55.5      31.7       87.6        77.5
        rf       kalman_cv   89.2     31.8      37.1       85.7        61.6
        rf      kalman_gap   90.3     42.7      30.4       71.0        83.7
        rf      kalman_rts   90.3     50.0      28.8       71.5        83.7
       cnn            none   59.8     43.3      31.0       51.0        53.5
       cnn     butterworth   61.3     56.0      29.1       58.5        55.0
       cnn    kalman_fixed   57.9     53.0      27.5       55.8        53.2
       cnn kalman_adaptive   59.7     53.3      32.7       59.1        54.1
       cnn         wavelet   57.5     49.9      28.7       47.3        50.7
       cnn        highpass   62.7     20.8      55.2       29.3        51.2
       cnn        bandpass   63.9     38.6      42.9       47.6        47.7
       cnn         detrend   60.3     46.0      34.9       54.1        54.8
       cnn        baseline   59.2     38.6      38.0       50.0        52.6
       cnn          hampel   59.7     44.1      30.2       60.0        52.1
       cnn     interpolate   59.8     43.5      31.0       51.0        53.9
       cnn       dsp_chain   62.6     37.4      41.2       61.9        55.3
       cnn     kalman_bias   57.5     51.0      32.1       56.8        51.1
       cnn       kalman_cv   64.2     52.1      35.3       59.2        37.0
       cnn      kalman_gap   59.3     48.9      33.1       55.9        51.4
       cnn      kalman_rts   58.3     49.9      29.7       54.0        52.1
  cnn_lstm            none   60.2     31.6      31.7       43.8        52.9
  cnn_lstm     butterworth   58.1     53.4      28.5       56.1        53.6
  cnn_lstm    kalman_fixed   55.2     50.1      29.8       52.4        46.3
  cnn_lstm kalman_adaptive   60.4     44.5      30.9       56.3        54.3
  cnn_lstm         wavelet   59.3     51.4      32.3       47.8        53.5
  cnn_lstm        highpass   61.4     18.5      54.8       28.9        51.0
  cnn_lstm        bandpass   60.7     33.6      39.3       44.2        44.5
  cnn_lstm         detrend   60.4     28.7      37.5       41.1        54.6
  cnn_lstm        baseline   57.8     27.8      40.2       39.2        52.3
  cnn_lstm          hampel   60.3     39.4      30.9       60.2        53.2
  cnn_lstm     interpolate   59.1     34.1      31.7       44.0        51.7
  cnn_lstm       dsp_chain   59.4     32.1      36.9       58.8        49.3
  cnn_lstm     kalman_bias   57.9     49.3      31.7       57.0        50.7
  cnn_lstm       kalman_cv   63.1     44.7      36.7       57.5        35.2
  cnn_lstm      kalman_gap   59.7     38.2      31.0       47.8        54.3
  cnn_lstm      kalman_rts   61.4     42.5      30.0       47.7        56.3
```


## Main grid: paired change vs no preprocessing

255 of 585 comparisons significant (helps 128, hurts 127).

Mean change (accuracy points) by preprocessing and corruption, averaged over models and severities:

```
corruption       awgn  drift  dropout  spikes
prep                                         
bandpass         -2.8    2.0    -10.5    -4.6
baseline         -4.5   11.5     -1.5    -1.6
butterworth      12.7   -2.4     -1.2     4.3
detrend          -0.4    5.6      0.6    -0.2
dsp_chain        -3.6    0.8     -4.0     3.6
hampel            2.0   -0.7     -0.4     7.4
highpass        -16.3   11.9     -6.1   -12.1
interpolate       0.2   -0.1      0.3    -0.1
kalman_adaptive   6.7    0.0      0.7     5.8
kalman_bias       7.8   -0.1     -1.6     5.2
kalman_cv         4.0    3.3     -6.3     7.5
kalman_fixed      9.7   -3.6     -3.4     2.2
kalman_gap        2.9    0.2      0.2     2.3
kalman_rts        4.9   -0.7      0.8     2.0
wavelet           9.9   -1.1     -1.0    -0.6
```

Clean-data effect (points):

```
   model            prep  delta  significant
     cnn        bandpass   4.07        False
     cnn        baseline  -0.63        False
     cnn     butterworth   1.50         True
     cnn         detrend   0.49        False
     cnn       dsp_chain   2.75        False
     cnn          hampel  -0.12        False
     cnn        highpass   2.86        False
     cnn     interpolate  -0.06        False
     cnn kalman_adaptive  -0.17        False
     cnn     kalman_bias  -2.35        False
     cnn       kalman_cv   4.35        False
     cnn    kalman_fixed  -1.90         True
     cnn      kalman_gap  -0.50        False
     cnn      kalman_rts  -1.51        False
     cnn         wavelet  -2.38        False
cnn_lstm        bandpass   0.55        False
cnn_lstm        baseline  -2.36         True
cnn_lstm     butterworth  -2.06         True
cnn_lstm         detrend   0.19        False
cnn_lstm       dsp_chain  -0.82        False
cnn_lstm          hampel   0.07        False
cnn_lstm        highpass   1.21        False
cnn_lstm     interpolate  -1.13        False
cnn_lstm kalman_adaptive   0.16        False
cnn_lstm     kalman_bias  -2.34        False
cnn_lstm       kalman_cv   2.91        False
cnn_lstm    kalman_fixed  -5.01         True
cnn_lstm      kalman_gap  -0.45        False
cnn_lstm      kalman_rts   1.21        False
cnn_lstm         wavelet  -0.89        False
      rf        bandpass -13.88         True
      rf        baseline  -1.30         True
      rf     butterworth  -3.47         True
      rf         detrend  -0.56         True
      rf       dsp_chain -13.03         True
      rf          hampel  -0.25        False
      rf        highpass  -8.41         True
      rf     interpolate   0.00        False
      rf kalman_adaptive   0.14        False
      rf     kalman_bias  -1.07         True
      rf       kalman_cv  -1.04         True
      rf    kalman_fixed  -1.42        False
      rf      kalman_gap   0.10        False
      rf      kalman_rts   0.09        False
      rf         wavelet   0.15        False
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
  "cutoff": 3.0
 },
 "kalman_fixed": {
  "q": 0.2,
  "r": 2.0
 },
 "kalman_adaptive": {
  "q": 0.5,
  "alpha": 1.0
 },
 "wavelet": {
  "level": 2,
  "thr_scale": 1.0
 },
 "highpass": {
  "cutoff": 0.5
 },
 "bandpass": {
  "low": 0.3
 },
 "detrend": {
  "order": 1,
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
  "q_d": 0.0001,
  "keep_mean": true
 },
 "kalman_cv": {
  "q": 0.1,
  "alpha": 0.5
 },
 "kalman_gap": {
  "q": 2.0,
  "alpha": 1.0
 },
 "kalman_rts": {
  "q": 2.0,
  "alpha": 1.0
 }
}
```
