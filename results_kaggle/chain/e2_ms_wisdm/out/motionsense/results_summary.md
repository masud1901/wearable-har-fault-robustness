# Results summary (generated)

Accuracy numbers are subject-averaged over the held-out test subjects, mean over seeds; '*' / CIs are 95% bootstrap intervals over subjects. Corruptions are synthetic stress tests.

## Main grid: accuracy (%) at the severe level and clean

```
Unnamed: 0      Unnamed: 1  clean  awgn_L3  drift_L3  spikes_L3  dropout_L3
        rf            none   96.6     26.3      20.1       69.8        86.5
        rf     butterworth   96.7     32.0      20.6       73.8        86.1
        rf    kalman_fixed   96.7     29.2      20.5       71.9        86.0
        rf kalman_adaptive   96.8     39.5      19.7       91.3        86.4
        rf         wavelet   96.9     32.2      20.3       70.6        85.7
        rf        highpass   94.0     21.5      46.0       48.7        57.9
        rf        bandpass   94.7     22.5      66.6       43.9        57.4
        rf         detrend   96.4     27.7      54.5       65.6        85.3
        rf        baseline   96.3     18.1      79.7       62.4        81.7
        rf          hampel   96.7     28.8      22.0       96.6        85.8
        rf     interpolate   96.6     26.3      20.1       69.8        83.5
        rf       dsp_chain   94.9     21.7      66.1       94.2        79.5
        rf     kalman_bias   96.1     42.0      17.2       93.3        84.7
        rf       kalman_cv   96.2     28.3      19.3       88.3        72.3
        rf      kalman_gap   96.8     37.5      20.5       91.1        85.1
        rf      kalman_rts   96.5     30.5      20.9       75.7        81.0
       cnn            none   86.9     31.3      31.0       67.1        83.2
       cnn     butterworth   85.8     38.1      26.5       63.7        82.4
       cnn    kalman_fixed   88.5     43.1      31.3       71.3        83.8
       cnn kalman_adaptive   90.0     66.5      29.1       89.4        86.0
       cnn         wavelet   88.7     53.7      29.4       64.9        84.1
       cnn        highpass   82.5     20.7      36.3       44.3        41.9
       cnn        bandpass   84.0     25.1      54.0       40.1        44.2
       cnn         detrend   88.3     34.5      54.4       70.0        85.1
       cnn        baseline   87.2     29.0      56.6       61.5        79.1
       cnn          hampel   87.8     40.3      25.9       87.7        82.8
       cnn     interpolate   88.0     32.9      28.1       63.4        78.7
       cnn       dsp_chain   84.0     21.5      51.4       83.3        76.0
       cnn     kalman_bias   87.4     67.9      38.5       85.8        79.8
       cnn       kalman_cv   86.9     57.7      39.3       83.2        65.1
       cnn      kalman_gap   90.0     66.8      28.9       89.5        80.6
       cnn      kalman_rts   89.3     37.4      34.3       77.8        81.2
  cnn_lstm            none   88.2     23.2      28.5       47.8        81.7
  cnn_lstm     butterworth   90.3     39.6      33.6       57.2        84.4
  cnn_lstm    kalman_fixed   88.2     30.2      29.5       55.6        83.8
  cnn_lstm kalman_adaptive   88.6     49.7      26.5       87.6        81.3
  cnn_lstm         wavelet   89.1     40.8      30.2       49.6        83.7
  cnn_lstm        highpass   75.2     14.8      35.5       32.1        51.4
  cnn_lstm        bandpass   76.0     25.4      53.4       36.5        53.2
  cnn_lstm         detrend   89.5     30.1      48.2       53.7        82.2
  cnn_lstm        baseline   91.6     26.8      53.0       47.9        83.2
  cnn_lstm          hampel   89.6     23.9      26.7       89.3        81.9
  cnn_lstm     interpolate   88.0     20.7      28.0       44.5        79.9
  cnn_lstm       dsp_chain   79.0     27.5      54.5       78.5        70.2
  cnn_lstm     kalman_bias   89.1     55.4      34.8       87.0        80.8
  cnn_lstm       kalman_cv   89.6     44.0      43.1       84.2        67.2
  cnn_lstm      kalman_gap   90.4     52.2      26.1       89.1        79.9
  cnn_lstm      kalman_rts   89.2     23.5      27.1       58.7        78.9
```


## Main grid: paired change vs no preprocessing

372 of 585 comparisons significant (helps 228, hurts 144).

Mean change (accuracy points) by preprocessing and corruption, averaged over models and severities:

```
corruption       awgn  drift  dropout  spikes
prep                                         
bandpass        -14.5   11.6    -28.0   -18.5
baseline         -3.3   23.8     -0.5    -1.4
butterworth       4.6   -0.2      0.4     1.4
detrend           2.4   18.8      0.6     0.9
dsp_chain       -13.9   11.8     -5.7     6.8
hampel            2.3   -0.6     -0.1    12.3
highpass        -17.1    0.2    -29.1   -17.9
interpolate      -0.9   -0.5     -0.4    -0.9
kalman_adaptive  13.1    1.5      0.9    11.7
kalman_bias      14.6    4.7     -0.2    10.9
kalman_cv         7.8    5.1     -7.1     9.5
kalman_fixed      4.2    0.8      0.7     2.3
kalman_gap       12.8    1.9      0.7    12.3
kalman_rts        1.4    1.3     -0.5     4.0
wavelet           8.6    0.3      0.7     0.3
```

Clean-data effect (points):

```
   model            prep  delta  significant
     cnn        bandpass  -2.90        False
     cnn        baseline   0.32        False
     cnn     butterworth  -1.11        False
     cnn         detrend   1.41        False
     cnn       dsp_chain  -2.92         True
     cnn          hampel   0.87        False
     cnn        highpass  -4.45         True
     cnn     interpolate   1.09        False
     cnn kalman_adaptive   3.07         True
     cnn     kalman_bias   0.48        False
     cnn       kalman_cv  -0.07        False
     cnn    kalman_fixed   1.61         True
     cnn      kalman_gap   3.07         True
     cnn      kalman_rts   2.37         True
     cnn         wavelet   1.75         True
cnn_lstm        bandpass -12.25         True
cnn_lstm        baseline   3.35         True
cnn_lstm     butterworth   2.10         True
cnn_lstm         detrend   1.28        False
cnn_lstm       dsp_chain  -9.20         True
cnn_lstm          hampel   1.35        False
cnn_lstm        highpass -13.04         True
cnn_lstm     interpolate  -0.18        False
cnn_lstm kalman_adaptive   0.42        False
cnn_lstm     kalman_bias   0.92        False
cnn_lstm       kalman_cv   1.40        False
cnn_lstm    kalman_fixed  -0.01        False
cnn_lstm      kalman_gap   2.24         True
cnn_lstm      kalman_rts   0.97        False
cnn_lstm         wavelet   0.91        False
      rf        bandpass  -1.92         True
      rf        baseline  -0.34        False
      rf     butterworth   0.06        False
      rf         detrend  -0.19        False
      rf       dsp_chain  -1.68         True
      rf          hampel   0.06        False
      rf        highpass  -2.57         True
      rf     interpolate   0.00        False
      rf kalman_adaptive   0.14        False
      rf     kalman_bias  -0.53        False
      rf       kalman_cv  -0.44        False
      rf    kalman_fixed   0.11        False
      rf      kalman_gap   0.20        False
      rf      kalman_rts  -0.08        False
      rf         wavelet   0.24        False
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
  "size": 33,
  "keep_mean": true
 },
 "hampel": {
  "k": 2,
  "n_sigmas": 2.0
 },
 "kalman_bias": {
  "q_d": 0.01,
  "keep_mean": true
 },
 "kalman_cv": {
  "q": 0.1,
  "alpha": 1.0
 },
 "kalman_gap": {
  "q": 0.2,
  "alpha": 1.0
 },
 "kalman_rts": {
  "q": 2.0,
  "alpha": 0.5
 }
}
```
