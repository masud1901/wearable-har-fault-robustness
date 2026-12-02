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
        rf      kalman_rts   90.8     71.1      36.3       89.8        88.4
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
       cnn      kalman_rts   90.8     86.5      48.5       90.5        87.2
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
  cnn_lstm      kalman_rts   89.8     85.0      44.6       89.6        83.6
```


## Main grid: paired change vs no preprocessing

325 of 585 comparisons significant (helps 122, hurts 203).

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
kalman_rts       20.3   -2.0      0.4     6.5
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
     cnn      kalman_rts  -0.37        False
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
cnn_lstm      kalman_rts  -0.26        False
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
      rf      kalman_rts  -0.28        False
      rf         wavelet   0.16        False
```


## Feature-space Kalman: change vs the plain CNN (severe level, points)

```
                    Unnamed: 0  clean  awgn  drift  dropout  spikes
              V1 signal, fixed    0.0  14.1   -4.2     -0.1    11.7
           V1 signal, adaptive   -0.8  22.6   -3.6     -3.8    14.4
    V2 pre-pool plug-in, fixed   -0.1   0.1   -0.3     -0.3     0.1
 V2 pre-pool plug-in, adaptive   -0.0   0.2   -0.3     -0.2     0.1
    V2 pre-pool trained, fixed   -0.3   5.3    2.3     -0.4     1.2
 V2 pre-pool trained, adaptive   -1.0  -2.3    2.1     -4.9    -6.7
   V3 post-pool plug-in, fixed   -0.1  -0.1    1.6      1.0    -0.2
V3 post-pool plug-in, adaptive   -0.1  -1.1    1.2      1.2    -0.8
   V3 post-pool trained, fixed   -2.2  -4.6    3.9     -1.7    -9.6
V3 post-pool trained, adaptive   -1.3  -3.7    3.8      0.3   -10.1
```


## Feature-space Kalman: change after subtracting each variant's clean-data change

```
                    Unnamed: 0  awgn  drift  dropout  spikes
              V1 signal, fixed  14.1   -4.2     -0.1    11.7
           V1 signal, adaptive  23.5   -2.8     -3.0    15.2
    V2 pre-pool plug-in, fixed   0.2   -0.2     -0.2     0.2
 V2 pre-pool plug-in, adaptive   0.2   -0.3     -0.2     0.1
    V2 pre-pool trained, fixed   5.6    2.6     -0.1     1.5
 V2 pre-pool trained, adaptive  -1.3    3.0     -3.9    -5.7
   V3 post-pool plug-in, fixed  -0.0    1.6      1.1    -0.1
V3 post-pool plug-in, adaptive  -1.0    1.3      1.3    -0.7
   V3 post-pool trained, fixed  -2.4    6.1      0.4    -7.4
V3 post-pool trained, adaptive  -2.3    5.2      1.7    -8.8
```


## Training-free smoothing controls: change vs their own baseline

```
                  variant corruption  level  delta     lo    hi   sig
            ctrl_prob_ema      clean      0   0.12  -0.05  0.31 False
            ctrl_prob_ema       awgn      3   0.32   0.05  0.62  True
            ctrl_prob_ema      drift      3   1.95   1.46  2.39  True
            ctrl_prob_ema     spikes      3   0.16  -0.08  0.41 False
            ctrl_prob_ema    dropout      3   1.69   1.35  2.07  True
             ctrl_prob_ma      clean      0  -1.33  -1.60 -1.07  True
             ctrl_prob_ma       awgn      3  -0.56  -0.85 -0.27  True
             ctrl_prob_ma      drift      3   2.09   1.35  2.76  True
             ctrl_prob_ma     spikes      3  -1.04  -1.35 -0.77  True
             ctrl_prob_ma    dropout      3   0.76   0.34  1.19  True
            ctrl_feat_ema      clean      0  -0.07  -0.19  0.03 False
            ctrl_feat_ema       awgn      3   0.02  -0.23  0.31 False
            ctrl_feat_ema      drift      3   2.47   2.08  2.83  True
            ctrl_feat_ema     spikes      3  -0.04  -0.14  0.07 False
            ctrl_feat_ema    dropout      3   1.19   0.83  1.55  True
     v3_post_fixed_plugin      clean      0  -0.06  -0.28  0.15 False
     v3_post_fixed_plugin       awgn      3  -0.06  -0.29  0.16 False
     v3_post_fixed_plugin      drift      3   1.55   1.22  1.89  True
     v3_post_fixed_plugin     spikes      3  -0.19  -0.54  0.12 False
     v3_post_fixed_plugin    dropout      3   1.00   0.69  1.32  True
  v3_post_adaptive_plugin      clean      0  -0.09  -0.33  0.12 False
  v3_post_adaptive_plugin       awgn      3  -1.09  -1.41 -0.77  True
  v3_post_adaptive_plugin      drift      3   1.16   0.73  1.64  True
  v3_post_adaptive_plugin     spikes      3  -0.80  -1.15 -0.49  True
  v3_post_adaptive_plugin    dropout      3   1.25   0.84  1.63  True
        v3_post_fixed_e2e      clean      0  -2.17  -3.50 -1.17  True
        v3_post_fixed_e2e       awgn      3  -4.56  -5.63 -3.43  True
        v3_post_fixed_e2e      drift      3   3.93   2.54  5.29  True
        v3_post_fixed_e2e     spikes      3  -9.60 -10.76 -8.44  True
        v3_post_fixed_e2e    dropout      3  -1.74  -3.17 -0.45  True
     v3_post_adaptive_e2e      clean      0  -1.33  -2.48 -0.50  True
     v3_post_adaptive_e2e       awgn      3  -3.66  -4.98 -2.30  True
     v3_post_adaptive_e2e      drift      3   3.82   2.42  5.38  True
     v3_post_adaptive_e2e     spikes      3 -10.10 -11.57 -8.53  True
     v3_post_adaptive_e2e    dropout      3   0.35  -1.02  1.83 False
   v1_signal_kalman_fixed      clean      0   0.02  -0.56  0.70 False
   v1_signal_kalman_fixed       awgn      3  14.09  11.15 17.05  True
   v1_signal_kalman_fixed      drift      3  -4.20  -4.88 -3.58  True
   v1_signal_kalman_fixed     spikes      3  11.74   8.57 14.59  True
   v1_signal_kalman_fixed    dropout      3  -0.09  -1.48  1.34 False
v1_signal_kalman_adaptive      clean      0  -0.81  -1.69 -0.01  True
v1_signal_kalman_adaptive       awgn      3  22.64  18.86 26.29  True
v1_signal_kalman_adaptive      drift      3  -3.57  -4.77 -2.39  True
v1_signal_kalman_adaptive     spikes      3  14.41  10.63 17.64  True
v1_signal_kalman_adaptive    dropout      3  -3.77  -4.70 -2.92  True
```


## Post-pool Kalman minus training-free controls

```
                 kalman       control corruption  delta    lo    hi   sig
      v3_post_fixed_e2e ctrl_prob_ema      clean  -1.42 -2.89 -0.04  True
      v3_post_fixed_e2e ctrl_prob_ema       awgn  -6.49 -7.35 -5.62  True
      v3_post_fixed_e2e ctrl_prob_ema      drift   2.45 -0.04  4.58 False
      v3_post_fixed_e2e ctrl_prob_ema     spikes  -7.64 -8.65 -6.64  True
      v3_post_fixed_e2e ctrl_prob_ema    dropout   0.14 -1.00  1.17 False
      v3_post_fixed_e2e  ctrl_prob_ma      clean   0.03 -1.46  1.34 False
      v3_post_fixed_e2e  ctrl_prob_ma       awgn  -5.60 -6.48 -4.72  True
      v3_post_fixed_e2e  ctrl_prob_ma      drift   2.31  0.10  4.24  True
      v3_post_fixed_e2e  ctrl_prob_ma     spikes  -6.44 -7.34 -5.49  True
      v3_post_fixed_e2e  ctrl_prob_ma    dropout   1.08 -0.06  2.08 False
      v3_post_fixed_e2e ctrl_feat_ema      clean  -1.23 -2.77  0.17 False
      v3_post_fixed_e2e ctrl_feat_ema       awgn  -6.19 -6.98 -5.38  True
      v3_post_fixed_e2e ctrl_feat_ema      drift   1.93 -0.38  3.92 False
      v3_post_fixed_e2e ctrl_feat_ema     spikes  -7.44 -8.42 -6.41  True
      v3_post_fixed_e2e ctrl_feat_ema    dropout   0.64 -0.56  1.69 False
   v3_post_adaptive_e2e ctrl_prob_ema      clean  -0.58 -1.81  0.53 False
   v3_post_adaptive_e2e ctrl_prob_ema       awgn  -5.59 -6.09 -5.09  True
   v3_post_adaptive_e2e ctrl_prob_ema      drift   2.35  0.15  4.26  True
   v3_post_adaptive_e2e ctrl_prob_ema     spikes  -8.14 -9.27 -6.89  True
   v3_post_adaptive_e2e ctrl_prob_ema    dropout   2.23  1.11  3.34  True
   v3_post_adaptive_e2e  ctrl_prob_ma      clean   0.87 -0.38  1.93 False
   v3_post_adaptive_e2e  ctrl_prob_ma       awgn  -4.70 -5.23 -4.14  True
   v3_post_adaptive_e2e  ctrl_prob_ma      drift   2.21  0.21  3.95  True
   v3_post_adaptive_e2e  ctrl_prob_ma     spikes  -6.94 -8.01 -5.72  True
   v3_post_adaptive_e2e  ctrl_prob_ma    dropout   3.16  2.03  4.29  True
   v3_post_adaptive_e2e ctrl_feat_ema      clean  -0.38 -1.69  0.76 False
   v3_post_adaptive_e2e ctrl_feat_ema       awgn  -5.28 -5.72 -4.83  True
   v3_post_adaptive_e2e ctrl_feat_ema      drift   1.83 -0.21  3.63 False
   v3_post_adaptive_e2e ctrl_feat_ema     spikes  -7.94 -9.00 -6.79  True
   v3_post_adaptive_e2e ctrl_feat_ema    dropout   2.73  1.54  3.92  True
v3_post_adaptive_plugin ctrl_prob_ema      clean   0.66  0.08  1.26  True
v3_post_adaptive_plugin ctrl_prob_ema       awgn  -3.02 -4.95 -1.05  True
v3_post_adaptive_plugin ctrl_prob_ema      drift  -0.31 -1.80  1.24 False
v3_post_adaptive_plugin ctrl_prob_ema     spikes   1.15  0.43  1.88  True
v3_post_adaptive_plugin ctrl_prob_ema    dropout   3.13  2.05  4.08  True
v3_post_adaptive_plugin  ctrl_prob_ma      clean   2.11  1.63  2.62  True
v3_post_adaptive_plugin  ctrl_prob_ma       awgn  -2.13 -4.10 -0.16  True
v3_post_adaptive_plugin  ctrl_prob_ma      drift  -0.45 -1.71  1.00 False
v3_post_adaptive_plugin  ctrl_prob_ma     spikes   2.36  1.49  3.11  True
v3_post_adaptive_plugin  ctrl_prob_ma    dropout   4.06  2.92  5.09  True
v3_post_adaptive_plugin ctrl_feat_ema      clean   0.85  0.26  1.47  True
v3_post_adaptive_plugin ctrl_feat_ema       awgn  -2.72 -4.59 -0.79  True
v3_post_adaptive_plugin ctrl_feat_ema      drift  -0.83 -2.18  0.54 False
v3_post_adaptive_plugin ctrl_feat_ema     spikes   1.36  0.48  2.20  True
v3_post_adaptive_plugin ctrl_feat_ema    dropout   3.63  2.65  4.54  True
```


## Noise-aware training: absolute accuracy (%)

```
                      variant  clean  awgn  drift  spikes  dropout
                   aug_v0_cnn   91.0  89.5   77.3    90.5     88.5
aug_v1_signal_kalman_adaptive   91.0  89.9   75.7    90.7     88.3
      aug_v2_pre_adaptive_e2e   91.0  89.2   76.9    90.3     88.7
         aug_v2_pre_fixed_e2e   90.9  88.9   76.4    90.3     88.6
     aug_v3_post_adaptive_e2e   90.9  89.3   81.8    90.1     88.4
        aug_v3_post_fixed_e2e   90.5  89.4   82.4    90.0     88.9
                       v0_cnn   91.5  55.6   51.1    76.0     87.6
```


## Best-pipeline search: candidates ranked by validation score

```
                     candidate    backbone training        stage     family  clean_acc  clean_f1  mean_corrupted_acc  worst_condition_acc  worst_subject_acc  params      macs  cpu_ms  train_s  val_score  selected_by_val
           transformer|aug|hmm transformer      aug          hmm non-Kalman      91.39     90.68               90.56                84.86              66.54 22494.0  997152.0    1.43     8.51      92.67             True
                   cnn|aug|hmm         cnn      aug          hmm non-Kalman      92.43     91.60               91.63                85.98              71.33 20406.0 1223232.0    1.13     6.73      92.57            False
              cnn_lstm|aug|hmm    cnn_lstm      aug          hmm non-Kalman      90.98     90.37               89.38                82.61              64.18 22350.0  898848.0    1.46     6.90      92.09            False
          cnn|aug|kalman_logit         cnn      aug kalman_logit     Kalman      91.38     90.65               89.93                81.57              69.82 20406.0 1223232.0    1.13     6.73      92.04            False
                   cnn|aug|ema         cnn      aug          ema non-Kalman      91.49     90.75               90.08                81.42              69.75 20406.0 1223232.0    1.13     6.73      92.02            False
         transformer|aug|sigkf transformer      aug        sigkf     Kalman      89.55     88.83               87.82                77.12              63.53 22494.0  997152.0    1.43    15.71      91.99            False
  transformer|aug|kalman_logit transformer      aug kalman_logit     Kalman      90.59     89.94               88.77                79.67              65.45 22494.0  997152.0    1.43     8.51      91.88            False
           transformer|aug|ema transformer      aug          ema non-Kalman      90.59     89.92               88.71                79.14              65.31 22494.0  997152.0    1.43     8.51      91.87            False
                  cnn|aug|none         cnn      aug         none non-Kalman      91.41     90.70               89.54                78.68              69.45 20406.0 1223232.0    1.13     6.73      91.80            False
                 cnn|aug|sigkf         cnn      aug        sigkf     Kalman      90.64     90.26               88.58                77.02              65.43 20406.0 1223232.0    1.13    14.64      91.77            False
          transformer|aug|none transformer      aug         none non-Kalman      90.37     89.72               88.14                76.83              65.10 22494.0  997152.0    1.43     8.51      91.64            False
     cnn_lstm|aug|kalman_logit    cnn_lstm      aug kalman_logit     Kalman      90.02     89.35               88.04                78.76              64.02 22350.0  898848.0    1.46     6.90      91.57            False
              cnn_lstm|aug|ema    cnn_lstm      aug          ema non-Kalman      89.86     89.20               87.61                76.74              63.85 22350.0  898848.0    1.46     6.90      91.43            False
            cnn_lstm|aug|sigkf    cnn_lstm      aug        sigkf     Kalman      89.23     88.51               87.21                74.34              62.40 22350.0  898848.0    1.46    14.02      91.22            False
             cnn_lstm|aug|none    cnn_lstm      aug         none non-Kalman      89.62     88.94               87.21                75.17              63.52 22350.0  898848.0    1.46     6.90      91.20            False
            transformer|aug|ma transformer      aug           ma non-Kalman      89.30     88.54               87.59                78.47              65.22 22494.0  997152.0    1.43     8.51      90.69            False
       transformer|aug|kf_post transformer      aug      kf_post     Kalman      89.64     89.02               87.76                75.86              63.25 22590.0  997152.0    1.43     8.28      90.64            False
                    cnn|aug|ma         cnn      aug           ma non-Kalman      90.03     89.20               88.62                80.19              69.07 20406.0 1223232.0    1.13     6.73      90.56            False
               cnn|aug|kf_post         cnn      aug      kf_post     Kalman      90.92     90.15               89.46                81.78              69.16 20598.0 1223232.0    1.13     8.41      90.49            False
               cnn_lstm|aug|ma    cnn_lstm      aug           ma non-Kalman      88.68     87.92               86.76                76.72              63.48 22350.0  898848.0    1.46     6.90      90.17            False
         transformer|clean|hmm transformer    clean          hmm non-Kalman      92.65     92.25               81.87                52.42              64.43 22494.0  997152.0    1.42     6.66      89.69            False
          cnn_lstm|aug|kf_post    cnn_lstm      aug      kf_post     Kalman      87.31     86.27               84.01                69.48              60.86 22446.0  898848.0    1.46     7.79      89.54            False
       transformer|clean|sigkf transformer    clean        sigkf     Kalman      90.44     89.65               82.58                48.96              66.81 22494.0  997152.0    1.42    12.77      89.42            False
               cnn|clean|sigkf         cnn    clean        sigkf     Kalman      90.24     89.74               83.25                47.67              59.61 20406.0 1223232.0    1.31    11.63      89.08            False
                 cnn|clean|hmm         cnn    clean          hmm non-Kalman      90.86     90.20               81.37                50.10              60.26 20406.0 1223232.0    1.31     7.37      88.90            False
        cnn|clean|kalman_logit         cnn    clean kalman_logit     Kalman      90.30     89.69               80.81                50.62              60.60 20406.0 1223232.0    1.31     7.37      88.86            False
                 cnn|clean|ema         cnn    clean          ema non-Kalman      90.36     89.74               80.91                50.29              60.50 20406.0 1223232.0    1.31     7.37      88.86            False
                cnn|clean|none         cnn    clean         none non-Kalman      90.27     89.66               80.43                49.42              60.60 20406.0 1223232.0    1.31     7.37      88.68            False
transformer|clean|kalman_logit transformer    clean kalman_logit     Kalman      90.99     90.53               80.05                51.12              63.79 22494.0  997152.0    1.42     6.66      88.55            False
     transformer|clean|kf_post transformer    clean      kf_post     Kalman      89.50     88.47               79.60                51.29              61.21 22590.0  997152.0    1.42     5.05      88.38            False
         transformer|clean|ema transformer    clean          ema non-Kalman      91.00     90.55               79.88                50.30              63.79 22494.0  997152.0    1.42     6.66      88.37            False
             cnn|clean|kf_post         cnn    clean      kf_post     Kalman      90.14     89.37               79.27                51.87              62.71 20598.0 1223232.0    1.31     5.04      88.29            False
          cnn_lstm|clean|sigkf    cnn_lstm    clean        sigkf     Kalman      88.77     87.89               80.90                44.82              59.24 22350.0  898848.0    1.64    11.22      88.15            False
        transformer|clean|none transformer    clean         none non-Kalman      90.72     90.28               79.27                49.38              63.75 22494.0  997152.0    1.42     6.66      88.05            False
                  cnn|clean|ma         cnn    clean           ma non-Kalman      88.87     88.21               79.70                50.21              59.91 20406.0 1223232.0    1.31     7.37      87.44            False
          transformer|clean|ma transformer    clean           ma non-Kalman      89.66     89.17               78.84                50.25              63.10 22494.0  997152.0    1.42     6.66      87.15            False
            cnn_lstm|clean|hmm    cnn_lstm    clean          hmm non-Kalman      91.28     90.36               78.35                48.19              62.48 22350.0  898848.0    1.64     4.82      86.88            False
   cnn_lstm|clean|kalman_logit    cnn_lstm    clean kalman_logit     Kalman      90.14     89.15               77.27                48.73              62.12 22350.0  898848.0    1.64     4.82      86.18            False
            cnn_lstm|clean|ema    cnn_lstm    clean          ema non-Kalman      90.11     89.14               76.98                47.64              61.91 22350.0  898848.0    1.64     4.82      85.88            False
        cnn_lstm|clean|kf_post    cnn_lstm    clean      kf_post     Kalman      89.19     88.42               77.08                47.07              60.18 22446.0  898848.0    1.64     4.77      85.47            False
           cnn_lstm|clean|none    cnn_lstm    clean         none non-Kalman      89.86     88.89               76.30                46.64              61.59 22350.0  898848.0    1.64     4.82      85.38            False
             cnn_lstm|clean|ma    cnn_lstm    clean           ma non-Kalman      88.83     87.82               76.27                48.73              61.58 22350.0  898848.0    1.64     4.82      84.56            False
```


## Best Kalman-family minus best non-Kalman candidate (validation-selected)

```
              kalman          non_kalman     condition  delta    lo    hi  significant  ci_width  lo90  hi90  equivalent_1pt  n_subjects
cnn|aug|kalman_logit transformer|aug|hmm         clean  -0.01 -0.85  1.07        False      1.92 -0.72  0.86            True           9
cnn|aug|kalman_logit transformer|aug|hmm          awgn  -0.35 -1.29  0.77        False      2.06 -1.17  0.59           False           9
cnn|aug|kalman_logit transformer|aug|hmm         drift  -1.78 -2.95 -0.31         True      2.65 -2.81 -0.64           False           9
cnn|aug|kalman_logit transformer|aug|hmm        spikes  -0.03 -0.91  1.07        False      1.97 -0.77  0.86            True           9
cnn|aug|kalman_logit transformer|aug|hmm       dropout  -0.34 -1.49  1.00        False      2.49 -1.32  0.75           False           9
cnn|aug|kalman_logit transformer|aug|hmm all_corrupted  -0.63 -1.53  0.56        False      2.09 -1.43  0.35           False           9
```


## Literature comparison

```
                                                method  pooled_accuracy  subject_accuracy   sd                                                 input                                                                 split                                                                           note    source
Multiclass SVM, Gaussian kernel (Anguita et al., 2013)            96.00               NaN  NaN                             561 hand-crafted features                            official 21/9 subjects, 2,947 test windows features computed from median + 3rd-order Butterworth (20 Hz) filtered signals published
                        1D convnet (Ronao & Cho, 2016)            94.79               NaN  NaN                                  raw inertial signals          benchmark test set; split details not stated in the abstract                                     95.75% with added temporal FFT information published
                           LSTM-CNN (Xia et al., 2020)            95.78               NaN  NaN raw inertial signals, 128-sample windows, 50% overlap 22 training subjects, remaining subjects test (not the official 21/9)              95.80% in their results section; two-layer LSTM then convolutions published
                                         1D-CNN (ours)            93.20             92.62 1.02                                 raw 9-channel windows         official 21/9 subjects; final fit on all 21 training subjects                                   mean over 5 seeds; pooled = published metric this work
                                       CNN-LSTM (ours)            91.70             90.90 0.78                                 raw 9-channel windows         official 21/9 subjects; final fit on all 21 training subjects                                   mean over 5 seeds; pooled = published metric this work
                   Random Forest (ours, ~156 features)            93.50             93.15 0.19                         hand-crafted from raw windows         official 21/9 subjects; final fit on all 21 training subjects                                   mean over 5 seeds; pooled = published metric this work
   RBF one-vs-rest SVM on 561 official features (ours)            95.62             95.34  NaN                             561 official UCI features                                                official 21/9 subjects params {'estimator__C': 100.0, 'estimator__gamma': 0.0001}; pipeline benchmark this work
```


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
