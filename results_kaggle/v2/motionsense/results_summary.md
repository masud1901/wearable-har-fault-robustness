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
        rf      kalman_rts   96.7     44.7      16.1       91.5        87.2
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
       cnn      kalman_rts   89.5     77.3      30.2       89.0        82.7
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
  cnn_lstm      kalman_rts   89.2     56.4      23.4       88.0        80.5
```


## Main grid: paired change vs no preprocessing

374 of 585 comparisons significant (helps 231, hurts 143).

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
kalman_rts       20.6    0.8      1.4    11.7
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
     cnn      kalman_rts   2.56         True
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
cnn_lstm      kalman_rts   1.00        False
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
      rf      kalman_rts   0.03        False
      rf         wavelet   0.24        False
```


## Feature-space Kalman: change vs the plain CNN (severe level, points)

```
                    Unnamed: 0  clean  awgn  drift  dropout  spikes
              V1 signal, fixed   -1.4   4.1   -1.1     -1.0     0.2
           V1 signal, adaptive    1.1  29.4   -1.8      1.8    19.9
    V2 pre-pool plug-in, fixed   -0.0  -0.0    0.0     -0.0     0.0
 V2 pre-pool plug-in, adaptive   -0.0   0.0    0.0     -0.0     0.0
    V2 pre-pool trained, fixed   -0.6  -8.4   -8.2     -1.2    -8.3
 V2 pre-pool trained, adaptive   -1.7  -4.8   -4.4     -1.1    -6.1
   V3 post-pool plug-in, fixed    1.3   0.9    1.5      3.0     2.2
V3 post-pool plug-in, adaptive    1.7  -0.2    1.8      3.3     2.5
   V3 post-pool trained, fixed    1.4   0.5   11.9      4.4     8.3
V3 post-pool trained, adaptive    1.3  -3.4   10.3      4.9     4.8
```


## Feature-space Kalman: change after subtracting each variant's clean-data change

```
                    Unnamed: 0  awgn  drift  dropout  spikes
              V1 signal, fixed   5.4    0.2      0.4     1.5
           V1 signal, adaptive  28.2   -2.9      0.7    18.8
    V2 pre-pool plug-in, fixed   0.0    0.1      0.0     0.1
 V2 pre-pool plug-in, adaptive   0.1    0.0      0.0     0.0
    V2 pre-pool trained, fixed  -7.8   -7.6     -0.6    -7.7
 V2 pre-pool trained, adaptive  -3.0   -2.7      0.6    -4.4
   V3 post-pool plug-in, fixed  -0.4    0.2      1.7     0.9
V3 post-pool plug-in, adaptive  -1.9    0.1      1.6     0.7
   V3 post-pool trained, fixed  -0.9   10.5      3.0     6.9
V3 post-pool trained, adaptive  -4.8    9.0      3.5     3.4
```


## Training-free smoothing controls: change vs their own baseline

```
                  variant corruption  level  delta     lo    hi   sig
            ctrl_prob_ema      clean      0   0.19  -0.25  0.64 False
            ctrl_prob_ema       awgn      3   0.01  -0.75  0.81 False
            ctrl_prob_ema      drift      3   2.22   0.96  3.44  True
            ctrl_prob_ema     spikes      3   0.86  -0.32  1.93 False
            ctrl_prob_ema    dropout      3   2.56   1.80  3.45  True
             ctrl_prob_ma      clean      0   0.18  -0.19  0.60 False
             ctrl_prob_ma       awgn      3   0.39  -0.37  1.23 False
             ctrl_prob_ma      drift      3   1.56   0.20  2.81  True
             ctrl_prob_ma     spikes      3   1.05   0.26  1.91  True
             ctrl_prob_ma    dropout      3   2.38   1.68  3.13  True
            ctrl_feat_ema      clean      0   0.48   0.10  0.87  True
            ctrl_feat_ema       awgn      3  -0.49  -1.18  0.18 False
            ctrl_feat_ema      drift      3   1.90   1.01  2.75  True
            ctrl_feat_ema     spikes      3   0.84  -0.43  2.03 False
            ctrl_feat_ema    dropout      3   2.56   1.76  3.53  True
     v3_post_fixed_plugin      clean      0   1.30   0.74  1.90  True
     v3_post_fixed_plugin       awgn      3   0.92  -0.12  2.22 False
     v3_post_fixed_plugin      drift      3   1.46  -0.02  2.93 False
     v3_post_fixed_plugin     spikes      3   2.18   1.37  3.01  True
     v3_post_fixed_plugin    dropout      3   2.96   2.16  3.66  True
  v3_post_adaptive_plugin      clean      0   1.73   0.90  2.54  True
  v3_post_adaptive_plugin       awgn      3  -0.21  -1.55  1.23 False
  v3_post_adaptive_plugin      drift      3   1.82   0.04  3.48  True
  v3_post_adaptive_plugin     spikes      3   2.47   1.56  3.43  True
  v3_post_adaptive_plugin    dropout      3   3.28   2.47  4.14  True
        v3_post_fixed_e2e      clean      0   1.41  -0.11  2.87 False
        v3_post_fixed_e2e       awgn      3   0.53  -8.05  7.49 False
        v3_post_fixed_e2e      drift      3  11.86   7.17 15.95  True
        v3_post_fixed_e2e     spikes      3   8.29   5.35 11.62  True
        v3_post_fixed_e2e    dropout      3   4.39   1.91  6.93  True
     v3_post_adaptive_e2e      clean      0   1.34  -0.17  2.92 False
     v3_post_adaptive_e2e       awgn      3  -3.41 -10.39  3.28 False
     v3_post_adaptive_e2e      drift      3  10.31   5.63 14.34  True
     v3_post_adaptive_e2e     spikes      3   4.78   1.31  8.16  True
     v3_post_adaptive_e2e    dropout      3   4.89   2.40  7.59  True
   v1_signal_kalman_fixed      clean      0  -1.37  -3.04  0.09 False
   v1_signal_kalman_fixed       awgn      3   4.05   1.91  6.31  True
   v1_signal_kalman_fixed      drift      3  -1.14  -2.57  0.19 False
   v1_signal_kalman_fixed     spikes      3   0.18  -1.66  1.89 False
   v1_signal_kalman_fixed    dropout      3  -0.97  -1.85 -0.04  True
v1_signal_kalman_adaptive      clean      0   1.14   0.42  1.94  True
v1_signal_kalman_adaptive       awgn      3  29.35  26.56 32.02  True
v1_signal_kalman_adaptive      drift      3  -1.80  -3.41  0.03 False
v1_signal_kalman_adaptive     spikes      3  19.90  16.43 23.61  True
v1_signal_kalman_adaptive    dropout      3   1.83   0.21  3.59  True
```


## Post-pool Kalman minus training-free controls

```
                 kalman       control corruption  delta    lo    hi   sig
      v3_post_fixed_e2e ctrl_prob_ema      clean   3.52  1.84  5.23  True
      v3_post_fixed_e2e ctrl_prob_ema       awgn   3.82 -0.88  9.01 False
      v3_post_fixed_e2e ctrl_prob_ema      drift  10.36  8.24 13.33  True
      v3_post_fixed_e2e ctrl_prob_ema     spikes  14.48 10.84 17.77  True
      v3_post_fixed_e2e ctrl_prob_ema    dropout   2.67  0.63  4.82  True
      v3_post_fixed_e2e  ctrl_prob_ma      clean   3.53  1.94  5.19  True
      v3_post_fixed_e2e  ctrl_prob_ma       awgn   3.44 -1.10  8.41 False
      v3_post_fixed_e2e  ctrl_prob_ma      drift  11.01  8.83 13.99  True
      v3_post_fixed_e2e  ctrl_prob_ma     spikes  14.29 10.80 17.38  True
      v3_post_fixed_e2e  ctrl_prob_ma    dropout   2.86  0.83  4.98  True
      v3_post_fixed_e2e ctrl_feat_ema      clean   3.22  1.54  4.92  True
      v3_post_fixed_e2e ctrl_feat_ema       awgn   4.32 -0.39  9.52 False
      v3_post_fixed_e2e ctrl_feat_ema      drift  10.67  8.34 13.73  True
      v3_post_fixed_e2e ctrl_feat_ema     spikes  14.51 10.79 17.88  True
      v3_post_fixed_e2e ctrl_feat_ema    dropout   2.67  0.61  4.88  True
   v3_post_adaptive_e2e ctrl_prob_ema      clean   3.45  1.10  5.93  True
   v3_post_adaptive_e2e ctrl_prob_ema       awgn  -0.13 -5.71  4.90 False
   v3_post_adaptive_e2e ctrl_prob_ema      drift   8.80  6.11 11.99  True
   v3_post_adaptive_e2e ctrl_prob_ema     spikes  10.98  5.16 16.00  True
   v3_post_adaptive_e2e ctrl_prob_ema    dropout   3.18  0.84  5.42  True
   v3_post_adaptive_e2e  ctrl_prob_ma      clean   3.46  1.20  5.93  True
   v3_post_adaptive_e2e  ctrl_prob_ma       awgn  -0.51 -6.00  4.50 False
   v3_post_adaptive_e2e  ctrl_prob_ma      drift   9.45  6.84 12.66  True
   v3_post_adaptive_e2e  ctrl_prob_ma     spikes  10.79  5.27 15.58  True
   v3_post_adaptive_e2e  ctrl_prob_ma    dropout   3.36  1.10  5.54  True
   v3_post_adaptive_e2e ctrl_feat_ema      clean   3.16  0.80  5.63  True
   v3_post_adaptive_e2e ctrl_feat_ema       awgn   0.38 -5.22  5.30 False
   v3_post_adaptive_e2e ctrl_feat_ema      drift   9.11  6.46 12.31  True
   v3_post_adaptive_e2e ctrl_feat_ema     spikes  11.00  5.05 16.15  True
   v3_post_adaptive_e2e ctrl_feat_ema    dropout   3.18  0.86  5.43  True
v3_post_adaptive_plugin ctrl_prob_ema      clean   3.84  0.93  6.67  True
v3_post_adaptive_plugin ctrl_prob_ema       awgn   3.08 -3.73  8.28 False
v3_post_adaptive_plugin ctrl_prob_ema      drift   0.32 -3.23  3.47 False
v3_post_adaptive_plugin ctrl_prob_ema     spikes   8.67  4.00 13.44  True
v3_post_adaptive_plugin ctrl_prob_ema    dropout   1.56 -1.79  4.61 False
v3_post_adaptive_plugin  ctrl_prob_ma      clean   3.85  1.04  6.53  True
v3_post_adaptive_plugin  ctrl_prob_ma       awgn   2.70 -4.05  7.98 False
v3_post_adaptive_plugin  ctrl_prob_ma      drift   0.97 -2.78  4.23 False
v3_post_adaptive_plugin  ctrl_prob_ma     spikes   8.48  4.14 12.86  True
v3_post_adaptive_plugin  ctrl_prob_ma    dropout   1.75 -1.47  4.63 False
v3_post_adaptive_plugin ctrl_feat_ema      clean   3.54  0.61  6.36  True
v3_post_adaptive_plugin ctrl_feat_ema       awgn   3.58 -3.30  8.82 False
v3_post_adaptive_plugin ctrl_feat_ema      drift   0.63 -2.14  3.16 False
v3_post_adaptive_plugin ctrl_feat_ema     spikes   8.69  3.88 13.59  True
v3_post_adaptive_plugin ctrl_feat_ema    dropout   1.57 -1.86  4.63 False
```


## Noise-aware training: absolute accuracy (%)

```
                      variant  clean  awgn  drift  spikes  dropout
                   aug_v0_cnn   89.6  78.4   71.3    87.7     85.0
aug_v1_signal_kalman_adaptive   90.5  83.8   73.0    90.2     85.7
      aug_v2_pre_adaptive_e2e   90.4  79.6   69.3    87.3     86.7
         aug_v2_pre_fixed_e2e   89.7  78.6   70.6    87.3     86.0
     aug_v3_post_adaptive_e2e   90.7  85.8   72.7    89.7     88.4
        aug_v3_post_fixed_e2e   90.8  85.1   74.1    89.1     88.8
                       v0_cnn   90.2  39.4   32.8    70.7     85.3
```


## Best-pipeline search: candidates ranked by validation score

```
                     candidate    backbone training        stage     family  clean_acc  clean_f1  mean_corrupted_acc  worst_condition_acc  worst_subject_acc  params      macs  cpu_ms  train_s  val_score  selected_by_val
                   cnn|aug|hmm         cnn      aug          hmm non-Kalman      92.11     91.06               90.01                78.77              74.77 20406.0 1223232.0    1.54   158.08      96.10             True
          cnn|aug|kalman_logit         cnn      aug kalman_logit     Kalman      92.38     91.23               89.86                77.65              77.05 20406.0 1223232.0    1.54   158.08      95.79            False
                   cnn|aug|ema         cnn      aug          ema non-Kalman      91.79     90.67               89.14                75.86              76.31 20406.0 1223232.0    1.54   158.08      95.51            False
                    cnn|aug|ma         cnn      aug           ma non-Kalman      91.49     90.34               88.89                76.16              76.14 20406.0 1223232.0    1.54   158.08      95.18            False
           transformer|aug|hmm transformer      aug          hmm non-Kalman      90.96     89.35               90.08                83.74              78.57 22494.0  997152.0    1.20   124.91      95.09            False
  transformer|aug|kalman_logit transformer      aug kalman_logit     Kalman      91.88     90.22               90.62                83.97              77.82 22494.0  997152.0    1.20   124.91      94.49            False
           transformer|aug|ema transformer      aug          ema non-Kalman      91.35     89.68               90.07                82.48              77.59 22494.0  997152.0    1.20   124.91      94.11            False
               cnn|aug|kf_post         cnn      aug      kf_post     Kalman      90.74     89.46               87.88                72.71              71.72 20598.0 1223232.0    1.54   200.17      93.92            False
                  cnn|aug|none         cnn      aug         none non-Kalman      90.86     89.37               87.18                68.04              74.54 20406.0 1223232.0    1.54   158.08      93.88            False
            transformer|aug|ma transformer      aug           ma non-Kalman      90.90     89.16               89.54                81.67              77.02 22494.0  997152.0    1.20   124.91      93.71            False
     cnn_lstm|aug|kalman_logit    cnn_lstm      aug kalman_logit     Kalman      92.98     91.77               89.55                73.06              79.40 22350.0  898848.0    1.27    82.81      93.40            False
              cnn_lstm|aug|hmm    cnn_lstm      aug          hmm non-Kalman      92.73     91.65               88.76                71.06              76.60 22350.0  898848.0    1.27    82.81      93.21            False
              cnn_lstm|aug|ema    cnn_lstm      aug          ema non-Kalman      92.59     91.38               89.21                72.58              79.53 22350.0  898848.0    1.27    82.81      93.04            False
               cnn_lstm|aug|ma    cnn_lstm      aug           ma non-Kalman      92.26     90.90               88.60                70.21              78.93 22350.0  898848.0    1.27    82.81      92.83            False
                 cnn|aug|sigkf         cnn      aug        sigkf     Kalman      89.71     87.58               86.26                69.58              78.49 20406.0 1223232.0    1.54   163.56      92.60            False
          transformer|aug|none transformer      aug         none non-Kalman      90.04     87.84               86.56                67.70              74.32 22494.0  997152.0    1.20   124.91      91.79            False
         transformer|aug|sigkf transformer      aug        sigkf     Kalman      89.05     85.88               84.78                66.53              71.80 22494.0  997152.0    1.20   121.00      91.62            False
            cnn_lstm|aug|sigkf    cnn_lstm      aug        sigkf     Kalman      91.54     90.02               87.05                66.87              75.81 22350.0  898848.0    1.27    99.20      91.48            False
             cnn_lstm|aug|none    cnn_lstm      aug         none non-Kalman      90.94     89.05               86.11                61.92              75.40 22350.0  898848.0    1.27    82.81      91.28            False
       transformer|aug|kf_post transformer      aug      kf_post     Kalman      89.43     87.34               85.03                67.00              69.04 22590.0  997152.0    1.20   109.77      91.08            False
          cnn_lstm|aug|kf_post    cnn_lstm      aug      kf_post     Kalman      89.01     86.91               83.57                60.88              70.68 22446.0  898848.0    1.27   106.55      91.03            False
             cnn|clean|kf_post         cnn    clean      kf_post     Kalman      91.22     89.26               77.77                36.72              67.02 20598.0 1223232.0    1.11   171.15      88.31            False
        cnn|clean|kalman_logit         cnn    clean kalman_logit     Kalman      89.88     87.80               72.91                28.37              62.13 20406.0 1223232.0    1.11    93.60      85.12            False
     transformer|clean|kf_post transformer    clean      kf_post     Kalman      89.07     86.64               71.66                22.86              59.28 22590.0  997152.0    1.56   116.98      85.03            False
                 cnn|clean|ema         cnn    clean          ema non-Kalman      89.43     87.36               72.94                28.20              62.66 20406.0 1223232.0    1.11    93.60      84.92            False
transformer|clean|kalman_logit transformer    clean kalman_logit     Kalman      89.86     87.72               70.66                18.23              58.93 22494.0  997152.0    1.56   116.07      84.60            False
          cnn_lstm|clean|sigkf    cnn_lstm    clean        sigkf     Kalman      91.91     89.96               77.38                29.02              70.30 22350.0  898848.0    1.53    97.13      84.56            False
         transformer|clean|hmm transformer    clean          hmm non-Kalman      89.15     86.98               68.73                16.92              56.38 22494.0  997152.0    1.56   116.07      84.36            False
                  cnn|clean|ma         cnn    clean           ma non-Kalman      89.05     86.84               72.50                27.93              62.39 20406.0 1223232.0    1.11    93.60      84.35            False
               cnn|clean|sigkf         cnn    clean        sigkf     Kalman      89.74     87.12               77.44                26.74              66.36 20406.0 1223232.0    1.11   148.41      84.30            False
         transformer|clean|ema transformer    clean          ema non-Kalman      89.28     87.07               70.60                18.77              59.01 22494.0  997152.0    1.56   116.07      84.20            False
        cnn_lstm|clean|kf_post    cnn_lstm    clean      kf_post     Kalman      90.60     88.62               72.76                35.00              62.32 22446.0  898848.0    1.53    90.42      84.12            False
   cnn_lstm|clean|kalman_logit    cnn_lstm    clean kalman_logit     Kalman      88.70     87.63               68.17                25.48              55.97 22350.0  898848.0    1.53    76.22      84.01            False
          transformer|clean|ma transformer    clean           ma non-Kalman      89.05     86.83               70.32                18.70              58.76 22494.0  997152.0    1.56   116.07      83.78            False
            cnn_lstm|clean|ema    cnn_lstm    clean          ema non-Kalman      87.95     86.85               67.59                25.34              55.08 22350.0  898848.0    1.53    76.22      83.62            False
             cnn_lstm|clean|ma    cnn_lstm    clean           ma non-Kalman      87.79     86.71               67.53                25.01              55.24 22350.0  898848.0    1.53    76.22      83.32            False
            cnn_lstm|clean|hmm    cnn_lstm    clean          hmm non-Kalman      87.59     86.46               66.31                22.84              53.71 22350.0  898848.0    1.53    76.22      83.22            False
       transformer|clean|sigkf transformer    clean        sigkf     Kalman      87.50     85.52               74.43                29.31              66.77 22494.0  997152.0    1.56   124.31      83.16            False
                 cnn|clean|hmm         cnn    clean          hmm non-Kalman      87.94     86.37               70.33                18.66              60.86 20406.0 1223232.0    1.11    93.60      82.85            False
                cnn|clean|none         cnn    clean         none non-Kalman      87.63     84.78               70.76                27.95              60.25 20406.0 1223232.0    1.11    93.60      82.84            False
           cnn_lstm|clean|none    cnn_lstm    clean         none non-Kalman      87.10     85.53               66.21                26.58              54.55 22350.0  898848.0    1.53    76.22      81.37            False
        transformer|clean|none transformer    clean         none non-Kalman      88.16     85.73               67.77                19.56              57.49 22494.0  997152.0    1.56   116.07      81.27            False
```


## Best Kalman-family minus best non-Kalman candidate (validation-selected)

```
              kalman  non_kalman     condition  delta    lo   hi  significant  ci_width  lo90  hi90  equivalent_1pt  n_subjects
cnn|aug|kalman_logit cnn|aug|hmm         clean   0.27 -1.10 1.72        False      2.83 -0.92  1.49           False           8
cnn|aug|kalman_logit cnn|aug|hmm          awgn  -0.56 -1.82 0.73        False      2.55 -1.61  0.54           False           8
cnn|aug|kalman_logit cnn|aug|hmm         drift  -0.02 -1.35 1.37        False      2.72 -1.15  1.16           False           8
cnn|aug|kalman_logit cnn|aug|hmm        spikes  -0.16 -1.24 0.96        False      2.20 -1.08  0.79           False           8
cnn|aug|kalman_logit cnn|aug|hmm       dropout   0.14 -1.05 1.43        False      2.47 -0.90  1.24           False           8
cnn|aug|kalman_logit cnn|aug|hmm all_corrupted  -0.15 -1.29 1.04        False      2.33 -1.14  0.86           False           8
```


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
  "q": 0.2,
  "alpha": 1.0
 }
}
```
