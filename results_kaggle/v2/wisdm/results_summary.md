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
        rf      kalman_rts   75.8     44.8      36.3       63.4        65.2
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
       cnn      kalman_rts   78.0     47.0      42.1       70.6        66.5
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
  cnn_lstm      kalman_rts   77.8     45.1      46.6       69.4        65.7
```


## Main grid: paired change vs no preprocessing

263 of 585 comparisons significant (helps 80, hurts 183).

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
kalman_rts        2.0   -4.3      1.8    -0.7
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
     cnn      kalman_rts  -3.10         True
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
cnn_lstm      kalman_rts  -0.81        False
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
      rf      kalman_rts  -1.26        False
      rf         wavelet  -1.45        False
```


## Feature-space Kalman: change vs the plain CNN (severe level, points)

```
                    Unnamed: 0  clean  awgn  drift  dropout  spikes
              V1 signal, fixed   -0.7   2.0   -6.0      3.2     1.2
           V1 signal, adaptive   -2.2  10.4  -12.5      7.3     7.2
    V2 pre-pool plug-in, fixed   -0.0   0.0    0.0     -0.0    -0.1
 V2 pre-pool plug-in, adaptive   -0.0   0.0    0.0     -0.0    -0.1
    V2 pre-pool trained, fixed    0.5   0.4   -5.8     -1.2     1.8
 V2 pre-pool trained, adaptive   -0.4  -0.6   -0.2      4.0    -0.5
   V3 post-pool plug-in, fixed    1.2  -1.4    1.1      4.7     3.2
V3 post-pool plug-in, adaptive    1.3  -1.8    1.0      4.7     6.6
   V3 post-pool trained, fixed   -0.4  -0.0    8.9      0.7     5.1
V3 post-pool trained, adaptive    1.1  -1.3    9.2      8.0     6.5
```


## Feature-space Kalman: change after subtracting each variant's clean-data change

```
                    Unnamed: 0  awgn  drift  dropout  spikes
              V1 signal, fixed   2.7   -5.2      4.0     1.9
           V1 signal, adaptive  12.6  -10.3      9.5     9.3
    V2 pre-pool plug-in, fixed   0.0    0.1      0.0    -0.1
 V2 pre-pool plug-in, adaptive   0.0    0.0      0.0    -0.1
    V2 pre-pool trained, fixed  -0.1   -6.2     -1.7     1.3
 V2 pre-pool trained, adaptive  -0.2    0.2      4.3    -0.1
   V3 post-pool plug-in, fixed  -2.6   -0.1      3.4     2.0
V3 post-pool plug-in, adaptive  -3.1   -0.4      3.4     5.2
   V3 post-pool trained, fixed   0.3    9.3      1.1     5.4
V3 post-pool trained, adaptive  -2.4    8.1      6.9     5.4
```


## Training-free smoothing controls: change vs their own baseline

```
                  variant corruption  level  delta     lo    hi   sig
            ctrl_prob_ema      clean      0   1.28   0.69  1.94  True
            ctrl_prob_ema       awgn      3  -1.45  -1.86 -1.03  True
            ctrl_prob_ema      drift      3   0.51  -0.65  1.56 False
            ctrl_prob_ema     spikes      3   3.18   2.42  3.87  True
            ctrl_prob_ema    dropout      3   6.34   3.63  8.63  True
             ctrl_prob_ma      clean      0   0.85   0.18  1.61  True
             ctrl_prob_ma       awgn      3  -1.48  -1.92 -1.04  True
             ctrl_prob_ma      drift      3   0.90  -0.58  2.25 False
             ctrl_prob_ma     spikes      3   3.15   2.25  4.02  True
             ctrl_prob_ma    dropout      3   6.71   3.76  9.22  True
            ctrl_feat_ema      clean      0   1.22   0.56  1.96  True
            ctrl_feat_ema       awgn      3  -1.47  -1.89 -1.04  True
            ctrl_feat_ema      drift      3   0.84  -0.66  2.20 False
            ctrl_feat_ema     spikes      3   3.39   2.31  4.39  True
            ctrl_feat_ema    dropout      3   6.52   3.68  8.92  True
     v3_post_fixed_plugin      clean      0   1.22   0.55  1.88  True
     v3_post_fixed_plugin       awgn      3  -1.39  -1.80 -0.98  True
     v3_post_fixed_plugin      drift      3   1.07   0.03  2.28  True
     v3_post_fixed_plugin     spikes      3   3.23   2.30  4.17  True
     v3_post_fixed_plugin    dropout      3   4.65   2.61  6.69  True
  v3_post_adaptive_plugin      clean      0   1.34   0.48  2.10  True
  v3_post_adaptive_plugin       awgn      3  -1.78  -2.35 -1.21  True
  v3_post_adaptive_plugin      drift      3   0.96  -0.06  2.13 False
  v3_post_adaptive_plugin     spikes      3   6.57   4.71  7.97  True
  v3_post_adaptive_plugin    dropout      3   4.70   2.36  7.00  True
        v3_post_fixed_e2e      clean      0  -0.36  -5.36  3.98 False
        v3_post_fixed_e2e       awgn      3  -0.04  -0.58  0.49 False
        v3_post_fixed_e2e      drift      3   8.92   5.64 11.49  True
        v3_post_fixed_e2e     spikes      3   5.06   2.43  8.42  True
        v3_post_fixed_e2e    dropout      3   0.70  -2.67  4.05 False
     v3_post_adaptive_e2e      clean      0   1.10  -2.20  4.77 False
     v3_post_adaptive_e2e       awgn      3  -1.27  -1.74 -0.81  True
     v3_post_adaptive_e2e      drift      3   9.16   5.30 13.09  True
     v3_post_adaptive_e2e     spikes      3   6.54   2.63 11.01  True
     v3_post_adaptive_e2e    dropout      3   8.00   2.93 12.72  True
   v1_signal_kalman_fixed      clean      0  -0.75  -3.45  2.67 False
   v1_signal_kalman_fixed       awgn      3   2.00   1.08  3.26  True
   v1_signal_kalman_fixed      drift      3  -5.98  -8.46 -3.40  True
   v1_signal_kalman_fixed     spikes      3   1.18  -1.16  3.44 False
   v1_signal_kalman_fixed    dropout      3   3.24   0.30  6.15  True
v1_signal_kalman_adaptive      clean      0  -2.19  -5.50  0.15 False
v1_signal_kalman_adaptive       awgn      3  10.37  -0.36 20.07 False
v1_signal_kalman_adaptive      drift      3 -12.52 -16.08 -9.09  True
v1_signal_kalman_adaptive     spikes      3   7.15   2.33 11.65  True
v1_signal_kalman_adaptive    dropout      3   7.31   2.83 11.89  True
```


## Post-pool Kalman minus training-free controls

```
                 kalman       control corruption  delta     lo    hi   sig
      v3_post_fixed_e2e ctrl_prob_ema      clean  -2.76  -8.41  1.43 False
      v3_post_fixed_e2e ctrl_prob_ema       awgn   2.53   1.61  3.43  True
      v3_post_fixed_e2e ctrl_prob_ema      drift   6.07   3.33  8.73  True
      v3_post_fixed_e2e ctrl_prob_ema     spikes   2.55   0.08  5.62  True
      v3_post_fixed_e2e ctrl_prob_ema    dropout  -8.43 -11.80 -5.02  True
      v3_post_fixed_e2e  ctrl_prob_ma      clean  -2.33  -7.95  1.71 False
      v3_post_fixed_e2e  ctrl_prob_ma       awgn   2.57   1.63  3.48  True
      v3_post_fixed_e2e  ctrl_prob_ma      drift   5.67   2.95  8.50  True
      v3_post_fixed_e2e  ctrl_prob_ma     spikes   2.57   0.14  5.61  True
      v3_post_fixed_e2e  ctrl_prob_ma    dropout  -8.81 -12.45 -5.16  True
      v3_post_fixed_e2e ctrl_feat_ema      clean  -2.70  -8.39  1.51 False
      v3_post_fixed_e2e ctrl_feat_ema       awgn   2.56   1.62  3.46  True
      v3_post_fixed_e2e ctrl_feat_ema      drift   5.73   2.93  8.78  True
      v3_post_fixed_e2e ctrl_feat_ema     spikes   2.33  -0.14  5.24 False
      v3_post_fixed_e2e ctrl_feat_ema    dropout  -8.61 -11.90 -5.29  True
   v3_post_adaptive_e2e ctrl_prob_ema      clean  -1.30  -4.52  1.35 False
   v3_post_adaptive_e2e ctrl_prob_ema       awgn   1.30   0.79  1.85  True
   v3_post_adaptive_e2e ctrl_prob_ema      drift   6.31   2.26 10.07  True
   v3_post_adaptive_e2e ctrl_prob_ema     spikes   4.02   0.98  7.72  True
   v3_post_adaptive_e2e ctrl_prob_ema    dropout  -1.13  -3.71  2.98 False
   v3_post_adaptive_e2e  ctrl_prob_ma      clean  -0.87  -4.07  1.62 False
   v3_post_adaptive_e2e  ctrl_prob_ma       awgn   1.33   0.81  1.88  True
   v3_post_adaptive_e2e  ctrl_prob_ma      drift   5.91   1.63 10.04  True
   v3_post_adaptive_e2e  ctrl_prob_ma     spikes   4.04   0.87  7.83  True
   v3_post_adaptive_e2e  ctrl_prob_ma    dropout  -1.51  -4.17  2.67 False
   v3_post_adaptive_e2e ctrl_feat_ema      clean  -1.24  -4.46  1.39 False
   v3_post_adaptive_e2e ctrl_feat_ema       awgn   1.33   0.80  1.88  True
   v3_post_adaptive_e2e ctrl_feat_ema      drift   5.97   1.68 10.16  True
   v3_post_adaptive_e2e ctrl_feat_ema     spikes   3.80   1.09  7.15  True
   v3_post_adaptive_e2e ctrl_feat_ema    dropout  -1.31  -3.78  2.68 False
v3_post_adaptive_plugin ctrl_prob_ema      clean  -1.06  -3.62  1.58 False
v3_post_adaptive_plugin ctrl_prob_ema       awgn   0.79   0.50  1.06  True
v3_post_adaptive_plugin ctrl_prob_ema      drift  -1.89  -4.21  0.54 False
v3_post_adaptive_plugin ctrl_prob_ema     spikes   4.05   0.60  6.50  True
v3_post_adaptive_plugin ctrl_prob_ema    dropout  -4.44  -7.95 -1.37  True
v3_post_adaptive_plugin  ctrl_prob_ma      clean  -0.63  -3.17  1.89 False
v3_post_adaptive_plugin  ctrl_prob_ma       awgn   0.82   0.51  1.13  True
v3_post_adaptive_plugin  ctrl_prob_ma      drift  -2.29  -4.66  0.24 False
v3_post_adaptive_plugin  ctrl_prob_ma     spikes   4.07   0.71  6.45  True
v3_post_adaptive_plugin  ctrl_prob_ma    dropout  -4.81  -8.63 -1.46  True
v3_post_adaptive_plugin ctrl_feat_ema      clean  -1.00  -3.60  1.67 False
v3_post_adaptive_plugin ctrl_feat_ema       awgn   0.81   0.51  1.10  True
v3_post_adaptive_plugin ctrl_feat_ema      drift  -2.22  -4.46  0.20 False
v3_post_adaptive_plugin ctrl_feat_ema     spikes   3.83   0.05  6.45  True
v3_post_adaptive_plugin ctrl_feat_ema    dropout  -4.62  -8.03 -1.59  True
```


## Noise-aware training: absolute accuracy (%)

```
                      variant  clean  awgn  drift  spikes  dropout
                   aug_v0_cnn   74.4  60.9   62.4    71.8     67.0
aug_v1_signal_kalman_adaptive   75.5  55.3   63.5    74.8     71.7
      aug_v2_pre_adaptive_e2e   80.0  60.2   68.1    76.5     74.3
         aug_v2_pre_fixed_e2e   77.6  63.7   66.0    75.9     71.4
     aug_v3_post_adaptive_e2e   76.7  69.2   68.4    75.0     68.6
        aug_v3_post_fixed_e2e   76.2  70.4   67.8    75.4     66.3
                       v0_cnn   79.0  36.8   52.5    67.5     61.5
```


## Best-pipeline search: candidates ranked by validation score

```
                     candidate    backbone training        stage     family  clean_acc  clean_f1  mean_corrupted_acc  worst_condition_acc  worst_subject_acc  params     macs  cpu_ms  train_s  val_score  selected_by_val
                   cnn|aug|hmm         cnn      aug          hmm non-Kalman      78.14     62.10               75.28                67.57              32.19 18966.0 519744.0    1.14   104.22      84.37             True
          cnn|aug|kalman_logit         cnn      aug kalman_logit     Kalman      79.36     61.16               77.03                70.64              42.98 18966.0 519744.0    1.14   104.22      84.20            False
                   cnn|aug|ema         cnn      aug          ema non-Kalman      79.11     61.22               76.50                69.19              42.29 18966.0 519744.0    1.14   104.22      83.74            False
                    cnn|aug|ma         cnn      aug           ma non-Kalman      78.84     61.01               76.10                68.69              41.73 18966.0 519744.0    1.14   104.22      83.42            False
                  cnn|aug|none         cnn      aug         none non-Kalman      78.06     60.71               74.33                64.80              40.28 18966.0 519744.0    1.14   104.22      82.63            False
     cnn_lstm|aug|kalman_logit    cnn_lstm      aug kalman_logit     Kalman      78.96     59.52               76.31                65.94              28.37 21630.0 403488.0    1.29    59.40      81.84            False
               cnn|aug|kf_post         cnn      aug      kf_post     Kalman      76.64     56.25               73.87                68.50              18.46 19158.0 519744.0    1.14   133.52      81.84            False
              cnn_lstm|aug|ema    cnn_lstm      aug          ema non-Kalman      78.70     59.44               75.86                65.05              28.60 21630.0 403488.0    1.29    59.40      81.43            False
           transformer|aug|hmm transformer      aug          hmm non-Kalman      76.91     58.66               73.72                66.37              26.77 21774.0 428064.0    1.85    90.49      81.32            False
              cnn_lstm|aug|hmm    cnn_lstm      aug          hmm non-Kalman      78.74     60.86               74.88                62.78              20.86 21630.0 403488.0    1.29    59.40      81.29            False
  transformer|aug|kalman_logit transformer      aug kalman_logit     Kalman      78.50     57.56               76.00                68.90              37.11 21774.0 428064.0    1.85    90.49      81.27            False
               cnn_lstm|aug|ma    cnn_lstm      aug           ma non-Kalman      78.39     59.06               75.47                64.57              28.61 21630.0 403488.0    1.29    59.40      81.20            False
           transformer|aug|ema transformer      aug          ema non-Kalman      77.89     57.40               75.16                67.44              36.22 21774.0 428064.0    1.85    90.49      80.97            False
            transformer|aug|ma transformer      aug           ma non-Kalman      77.90     57.22               75.34                68.11              35.92 21774.0 428064.0    1.85    90.49      80.74            False
                 cnn|aug|sigkf         cnn      aug        sigkf     Kalman      78.76     59.85               74.79                60.25              41.53 18966.0 519744.0    1.14   111.05      80.46            False
             cnn_lstm|aug|none    cnn_lstm      aug         none non-Kalman      78.06     59.42               74.02                61.95              29.57 21630.0 403488.0    1.29    59.40      80.08            False
             cnn|clean|kf_post         cnn    clean      kf_post     Kalman      80.53     60.75               72.08                35.55              33.01 19158.0 519744.0    0.88   117.35      79.94            False
         transformer|aug|sigkf transformer      aug        sigkf     Kalman      72.80     57.36               68.71                54.13              29.87 21774.0 428064.0    1.85    91.87      79.46            False
          transformer|aug|none transformer      aug         none non-Kalman      77.00     57.39               72.93                63.90              34.15 21774.0 428064.0    1.85    90.49      79.39            False
       transformer|aug|kf_post transformer      aug      kf_post     Kalman      77.07     58.76               73.15                61.79              29.21 21870.0 428064.0    1.85    85.25      79.38            False
            cnn_lstm|aug|sigkf    cnn_lstm      aug        sigkf     Kalman      74.70     57.78               69.85                53.61              21.98 21630.0 403488.0    1.29    58.84      79.35            False
        cnn|clean|kalman_logit         cnn    clean kalman_logit     Kalman      80.22     60.99               69.66                34.49              35.33 18966.0 519744.0    0.88    73.85      78.53            False
          cnn_lstm|aug|kf_post    cnn_lstm      aug      kf_post     Kalman      77.52     51.88               74.68                68.14              53.62 21726.0 403488.0    1.29    67.17      78.40            False
                 cnn|clean|ema         cnn    clean          ema non-Kalman      80.17     60.90               69.63                34.47              35.39 18966.0 519744.0    0.88    73.85      78.15            False
                  cnn|clean|ma         cnn    clean           ma non-Kalman      79.77     60.52               69.28                34.60              35.41 18966.0 519744.0    0.88    73.85      77.93            False
                 cnn|clean|hmm         cnn    clean          hmm non-Kalman      79.62     62.02               68.82                34.53              30.42 18966.0 519744.0    0.88    73.85      77.90            False
transformer|clean|kalman_logit transformer    clean kalman_logit     Kalman      79.14     59.98               70.22                35.76              35.49 21774.0 428064.0    1.50    78.47      77.73            False
         transformer|clean|ema transformer    clean          ema non-Kalman      78.89     59.67               70.10                36.06              35.38 21774.0 428064.0    1.50    78.47      77.65            False
   cnn_lstm|clean|kalman_logit    cnn_lstm    clean kalman_logit     Kalman      78.77     59.77               69.07                37.81              31.11 21630.0 403488.0    1.33    53.74      77.53            False
          transformer|clean|ma transformer    clean           ma non-Kalman      78.62     59.41               69.91                35.84              35.23 21774.0 428064.0    1.50    78.47      77.39            False
         transformer|clean|hmm transformer    clean          hmm non-Kalman      78.85     61.18               69.73                35.44              29.49 21774.0 428064.0    1.50    78.47      77.38            False
            cnn_lstm|clean|hmm    cnn_lstm    clean          hmm non-Kalman      78.76     61.40               68.01                37.90              24.21 21630.0 403488.0    1.33    53.74      77.27            False
               cnn|clean|sigkf         cnn    clean        sigkf     Kalman      73.29     57.22               64.56                42.11              16.73 18966.0 519744.0    0.88    99.77      77.23            False
        cnn_lstm|clean|kf_post    cnn_lstm    clean      kf_post     Kalman      76.24     54.14               68.23                37.35              46.32 21726.0 403488.0    1.33    58.95      77.11            False
            cnn_lstm|clean|ema    cnn_lstm    clean          ema non-Kalman      78.83     60.25               68.26                38.57              30.27 21630.0 403488.0    1.33    53.74      76.91            False
             cnn_lstm|clean|ma    cnn_lstm    clean           ma non-Kalman      78.56     59.90               68.13                38.65              30.60 21630.0 403488.0    1.33    53.74      76.85            False
     transformer|clean|kf_post transformer    clean      kf_post     Kalman      77.16     59.15               67.09                34.58              25.19 21870.0 428064.0    1.50    88.49      76.56            False
                cnn|clean|none         cnn    clean         none non-Kalman      79.29     60.71               67.55                34.99              35.28 18966.0 519744.0    0.88    73.85      76.36            False
        transformer|clean|none transformer    clean         none non-Kalman      78.19     59.85               67.64                37.10              34.97 21774.0 428064.0    1.50    78.47      75.66            False
          cnn_lstm|clean|sigkf    cnn_lstm    clean        sigkf     Kalman      73.94     58.28               64.91                43.98              26.22 21630.0 403488.0    1.33    57.53      75.57            False
       transformer|clean|sigkf transformer    clean        sigkf     Kalman      72.70     56.42               64.45                44.62              25.50 21774.0 428064.0    1.50    81.70      75.35            False
           cnn_lstm|clean|none    cnn_lstm    clean         none non-Kalman      77.96     59.87               66.32                39.27              30.24 21630.0 403488.0    1.33    53.74      75.20            False
```


## Best Kalman-family minus best non-Kalman candidate (validation-selected)

```
              kalman  non_kalman     condition  delta    lo   hi  significant  ci_width  lo90  hi90  equivalent_1pt  n_subjects
cnn|aug|kalman_logit cnn|aug|hmm         clean   1.21 -1.40 4.06        False      5.46 -1.06  3.50           False          12
cnn|aug|kalman_logit cnn|aug|hmm          awgn   2.00 -1.59 5.59        False      7.18 -0.92  5.06           False          12
cnn|aug|kalman_logit cnn|aug|hmm         drift   2.60 -0.26 5.56        False      5.82  0.19  5.05           False          12
cnn|aug|kalman_logit cnn|aug|hmm        spikes   0.67 -2.05 3.59        False      5.64 -1.66  3.03           False          12
cnn|aug|kalman_logit cnn|aug|hmm       dropout   1.74 -1.02 4.65        False      5.68 -0.65  4.17           False          12
cnn|aug|kalman_logit cnn|aug|hmm all_corrupted   1.75 -1.20 4.86        False      6.06 -0.76  4.31           False          12
```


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
  "alpha": 1.0
 }
}
```
