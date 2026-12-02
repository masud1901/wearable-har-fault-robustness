# Results summary (generated)

Accuracy numbers are subject-averaged over the held-out test subjects, mean over seeds; '*' / CIs are 95% bootstrap intervals over subjects. Corruptions are synthetic stress tests.

## Main grid: accuracy (%) at the severe level and clean

```
Unnamed: 0      Unnamed: 1  clean  awgn_L3  drift_L3  spikes_L3  dropout_L3
        rf            none   90.2     34.3      29.7       61.5        81.1
        rf     butterworth   88.8     52.3      28.1       74.5        78.4
        rf    kalman_fixed   88.8     55.2      27.3       75.4        77.1
        rf kalman_adaptive   90.3     52.1      28.7       83.2        82.8
        rf         wavelet   90.3     54.9      30.6       61.0        81.2
       cnn            none   59.9     43.7      31.4       51.0        53.9
       cnn     butterworth   56.9     50.4      29.4       53.6        52.7
       cnn    kalman_fixed   58.1     53.2      28.0       55.8        54.4
       cnn kalman_adaptive   60.8     55.0      33.4       60.0        55.4
       cnn         wavelet   57.8     49.9      29.1       47.1        51.2
  cnn_lstm            none   58.1     31.2      32.1       43.5        52.4
  cnn_lstm     butterworth   56.1     47.2      29.9       52.1        51.2
  cnn_lstm    kalman_fixed   56.8     48.4      29.6       53.2        50.9
  cnn_lstm kalman_adaptive   61.9     45.6      34.3       58.8        56.2
  cnn_lstm         wavelet   57.6     49.1      30.4       46.0        49.8
```


## Main grid: paired change vs no preprocessing

72 of 156 comparisons significant (helps 49, hurts 23).

Mean change (accuracy points) by preprocessing and corruption, averaged over models and severities:

```
corruption       awgn  drift  dropout  spikes
prep                                         
butterworth       8.7   -2.4     -1.8     1.9
kalman_adaptive   7.8    1.5      2.4     6.9
kalman_fixed     10.1   -3.3     -1.7     2.8
wavelet           9.3   -1.6     -1.3    -1.2
```

Clean-data effect (points):

```
   model            prep  delta  significant
     cnn     butterworth  -2.97        False
     cnn kalman_adaptive   0.91        False
     cnn    kalman_fixed  -1.81        False
     cnn         wavelet  -2.07        False
cnn_lstm     butterworth  -1.94        False
cnn_lstm kalman_adaptive   3.85         True
cnn_lstm    kalman_fixed  -1.30        False
cnn_lstm         wavelet  -0.50        False
      rf     butterworth  -1.40        False
      rf kalman_adaptive   0.14        False
      rf    kalman_fixed  -1.42        False
      rf         wavelet   0.15        False
```


## Feature-space Kalman: change vs the plain CNN (severe level, points)

```
                    Unnamed: 0  clean  awgn  drift  dropout  spikes
              V1 signal, fixed   -4.4   3.9   -5.3     -3.0    -0.1
           V1 signal, adaptive   -2.3   4.7    0.3     -1.2     3.6
    V2 pre-pool plug-in, fixed   -0.0   0.0   -0.0     -0.1     0.1
 V2 pre-pool plug-in, adaptive   -0.3  -0.1   -0.3     -0.4     0.1
    V2 pre-pool trained, fixed   -0.4  -3.2    1.0     -2.3    -1.7
 V2 pre-pool trained, adaptive   -2.6  -5.9   -2.0     -2.8    -4.8
   V3 post-pool plug-in, fixed    3.2   3.3   11.5      5.0     3.0
V3 post-pool plug-in, adaptive    1.9   2.0   11.0      2.7     2.6
   V3 post-pool trained, fixed    0.0  -5.3    5.1      2.5    -2.0
V3 post-pool trained, adaptive    4.1   0.2    9.7      6.7     2.8
```


## Feature-space Kalman: change after subtracting each variant's clean-data change

```
                    Unnamed: 0  awgn  drift  dropout  spikes
              V1 signal, fixed   8.2   -0.9      1.3     4.3
           V1 signal, adaptive   7.0    2.6      1.1     5.8
    V2 pre-pool plug-in, fixed   0.1   -0.0     -0.1     0.1
 V2 pre-pool plug-in, adaptive   0.2   -0.0     -0.1     0.4
    V2 pre-pool trained, fixed  -2.7    1.5     -1.8    -1.2
 V2 pre-pool trained, adaptive  -3.3    0.7     -0.1    -2.2
   V3 post-pool plug-in, fixed   0.0    8.3      1.7    -0.2
V3 post-pool plug-in, adaptive   0.1    9.1      0.8     0.7
   V3 post-pool trained, fixed  -5.3    5.0      2.5    -2.0
V3 post-pool trained, adaptive  -3.9    5.6      2.6    -1.3
```


## Training-free smoothing controls: change vs their own baseline

```
                  variant corruption  level  delta     lo    hi   sig
            ctrl_prob_ema      clean      0   3.39   1.23  5.76  True
            ctrl_prob_ema       awgn      3   2.15   0.74  4.30  True
            ctrl_prob_ema      drift      3   4.67   0.51  7.47  True
            ctrl_prob_ema     spikes      3   3.34   1.00  6.07  True
            ctrl_prob_ema    dropout      3   5.50   3.63  8.26  True
             ctrl_prob_ma      clean      0   2.92   0.90  4.64  True
             ctrl_prob_ma       awgn      3   1.73   0.35  3.65  True
             ctrl_prob_ma      drift      3   4.88   1.38  7.48  True
             ctrl_prob_ma     spikes      3   2.85   0.76  5.17  True
             ctrl_prob_ma    dropout      3   5.14   3.70  7.31  True
            ctrl_feat_ema      clean      0   3.14   0.80  5.92  True
            ctrl_feat_ema       awgn      3   1.95   0.95  3.84  True
            ctrl_feat_ema      drift      3   4.94   0.15  9.56  True
            ctrl_feat_ema     spikes      3   3.05   0.97  5.57  True
            ctrl_feat_ema    dropout      3   4.99   2.68  8.04  True
     v3_post_fixed_plugin      clean      0   3.25   0.69  6.09  True
     v3_post_fixed_plugin       awgn      3   3.27  -0.49  6.11 False
     v3_post_fixed_plugin      drift      3  11.50   4.87 14.92  True
     v3_post_fixed_plugin     spikes      3   3.01  -0.38  6.60 False
     v3_post_fixed_plugin    dropout      3   4.95   0.97  7.74  True
  v3_post_adaptive_plugin      clean      0   1.93   0.28  4.29  True
  v3_post_adaptive_plugin       awgn      3   2.02  -1.55  4.35 False
  v3_post_adaptive_plugin      drift      3  11.03   6.63 13.51  True
  v3_post_adaptive_plugin     spikes      3   2.62   0.03  5.52  True
  v3_post_adaptive_plugin    dropout      3   2.75   0.75  4.71  True
        v3_post_fixed_e2e      clean      0   0.04  -3.88  5.47 False
        v3_post_fixed_e2e       awgn      3  -5.27 -10.43  1.42 False
        v3_post_fixed_e2e      drift      3   5.08   2.38  7.10  True
        v3_post_fixed_e2e     spikes      3  -1.96  -7.86  7.10 False
        v3_post_fixed_e2e    dropout      3   2.54  -0.87  7.48 False
     v3_post_adaptive_e2e      clean      0   4.10  -0.23  6.46 False
     v3_post_adaptive_e2e       awgn      3   0.18  -3.69  3.62 False
     v3_post_adaptive_e2e      drift      3   9.73   5.77 16.31  True
     v3_post_adaptive_e2e     spikes      3   2.78   1.18  4.35  True
     v3_post_adaptive_e2e    dropout      3   6.68   6.00  7.48  True
   v1_signal_kalman_fixed      clean      0  -4.37  -6.71 -1.72  True
   v1_signal_kalman_fixed       awgn      3   3.87  -2.70 11.49 False
   v1_signal_kalman_fixed      drift      3  -5.26  -8.12 -1.69  True
   v1_signal_kalman_fixed     spikes      3  -0.12  -3.83  1.84 False
   v1_signal_kalman_fixed    dropout      3  -3.03  -4.64 -0.38  True
v1_signal_kalman_adaptive      clean      0  -2.29  -9.26  1.85 False
v1_signal_kalman_adaptive       awgn      3   4.73   0.16 10.82  True
v1_signal_kalman_adaptive      drift      3   0.29  -1.15  1.15 False
v1_signal_kalman_adaptive     spikes      3   3.56   1.12  6.14  True
v1_signal_kalman_adaptive    dropout      3  -1.15  -3.34  0.20 False
```


## Post-pool Kalman minus training-free controls

```
                 kalman       control corruption  delta     lo    hi   sig
      v3_post_fixed_e2e ctrl_prob_ema      clean   0.18  -6.99  4.19 False
      v3_post_fixed_e2e ctrl_prob_ema       awgn   0.64  -8.01 10.10 False
      v3_post_fixed_e2e ctrl_prob_ema      drift   4.22   2.02  7.37  True
      v3_post_fixed_e2e ctrl_prob_ema     spikes   0.04  -8.50  4.75 False
      v3_post_fixed_e2e ctrl_prob_ema    dropout  -1.58 -11.26  4.18 False
      v3_post_fixed_e2e  ctrl_prob_ma      clean   0.65  -5.87  4.52 False
      v3_post_fixed_e2e  ctrl_prob_ma       awgn   1.07  -7.36 10.33 False
      v3_post_fixed_e2e  ctrl_prob_ma      drift   4.00   2.01  6.50  True
      v3_post_fixed_e2e  ctrl_prob_ma     spikes   0.54  -7.59  5.07 False
      v3_post_fixed_e2e  ctrl_prob_ma    dropout  -1.22 -10.31  4.11 False
      v3_post_fixed_e2e ctrl_feat_ema      clean   0.43  -7.15  4.61 False
      v3_post_fixed_e2e ctrl_feat_ema       awgn   0.84  -7.55 10.44 False
      v3_post_fixed_e2e ctrl_feat_ema      drift   3.94  -0.06  7.73 False
      v3_post_fixed_e2e ctrl_feat_ema     spikes   0.33  -7.99  5.07 False
      v3_post_fixed_e2e ctrl_feat_ema    dropout  -1.07 -11.04  5.13 False
   v3_post_adaptive_e2e ctrl_prob_ema      clean   4.24   0.55  6.99  True
   v3_post_adaptive_e2e ctrl_prob_ema       awgn   6.09  -1.27 10.26 False
   v3_post_adaptive_e2e ctrl_prob_ema      drift   8.87   4.61 11.23  True
   v3_post_adaptive_e2e ctrl_prob_ema     spikes   4.79   2.00 10.20  True
   v3_post_adaptive_e2e ctrl_prob_ema    dropout   2.56  -2.91  9.18 False
   v3_post_adaptive_e2e  ctrl_prob_ma      clean   4.72   1.68  6.96  True
   v3_post_adaptive_e2e  ctrl_prob_ma       awgn   6.52  -0.62 10.66 False
   v3_post_adaptive_e2e  ctrl_prob_ma      drift   8.65   4.86 11.22  True
   v3_post_adaptive_e2e  ctrl_prob_ma     spikes   5.28   2.32 10.44  True
   v3_post_adaptive_e2e  ctrl_prob_ma    dropout   2.92  -1.96  9.11 False
   v3_post_adaptive_e2e ctrl_feat_ema      clean   4.50   0.40  7.48  True
   v3_post_adaptive_e2e ctrl_feat_ema       awgn   6.29  -0.81 10.05 False
   v3_post_adaptive_e2e ctrl_feat_ema      drift   8.59   5.51 11.12  True
   v3_post_adaptive_e2e ctrl_feat_ema     spikes   5.08   2.32 10.23  True
   v3_post_adaptive_e2e ctrl_feat_ema    dropout   3.07  -2.69 10.13 False
v3_post_adaptive_plugin ctrl_prob_ema      clean   2.07  -1.23  7.50 False
v3_post_adaptive_plugin ctrl_prob_ema       awgn   7.93   5.10 11.93  True
v3_post_adaptive_plugin ctrl_prob_ema      drift  10.16   8.43 11.61  True
v3_post_adaptive_plugin ctrl_prob_ema     spikes   4.63  -0.05  9.04 False
v3_post_adaptive_plugin ctrl_prob_ema    dropout  -1.37  -5.68  5.95 False
v3_post_adaptive_plugin  ctrl_prob_ma      clean   2.54  -0.11  7.47 False
v3_post_adaptive_plugin  ctrl_prob_ma       awgn   8.36   5.49 12.16  True
v3_post_adaptive_plugin  ctrl_prob_ma      drift   9.95   8.42 10.74  True
v3_post_adaptive_plugin  ctrl_prob_ma     spikes   5.12   0.28  9.29  True
v3_post_adaptive_plugin  ctrl_prob_ma    dropout  -1.01  -4.73  5.89 False
v3_post_adaptive_plugin ctrl_feat_ema      clean   2.32  -1.39  7.99 False
v3_post_adaptive_plugin ctrl_feat_ema       awgn   8.13   4.88 12.27  True
v3_post_adaptive_plugin ctrl_feat_ema      drift   9.89   6.34 11.97  True
v3_post_adaptive_plugin ctrl_feat_ema     spikes   4.92   0.28  9.08  True
v3_post_adaptive_plugin ctrl_feat_ema    dropout  -0.85  -5.46  6.91 False
```


## Noise-aware training: absolute accuracy (%)

```
                      variant  clean  awgn  drift  spikes  dropout
                   aug_v0_cnn   68.4  58.1   39.6    64.4     63.2
aug_v1_signal_kalman_adaptive   66.0  60.3   36.4    64.8     61.7
      aug_v2_pre_adaptive_e2e   64.3  52.6   36.9    58.8     57.7
         aug_v2_pre_fixed_e2e   64.3  53.2   38.5    59.1     58.0
     aug_v3_post_adaptive_e2e   65.9  59.8   48.1    63.3     60.1
        aug_v3_post_fixed_e2e   64.3  60.5   47.3    63.0     59.9
                       v0_cnn   62.5  49.2   32.8    56.0     56.3
```


## Best-pipeline search: candidates ranked by validation score

```
                     candidate    backbone training        stage     family  clean_acc  clean_f1  mean_corrupted_acc  worst_condition_acc  worst_subject_acc  params      macs  cpu_ms  train_s  val_score  selected_by_val
           transformer|aug|hmm transformer      aug          hmm non-Kalman      69.76     66.63               65.98                49.18              40.19 23868.0 1135680.0    1.27     8.33      89.58             True
          cnn|aug|kalman_logit         cnn      aug kalman_logit     Kalman      68.30     62.45               63.24                44.18              39.41 23148.0 1500288.0    0.96     7.67      88.79            False
              cnn_lstm|aug|hmm    cnn_lstm      aug          hmm non-Kalman      68.11     63.60               64.42                47.90              42.48 23724.0 1037376.0    1.10     7.29      88.78            False
  transformer|aug|kalman_logit transformer      aug kalman_logit     Kalman      69.92     66.69               65.99                49.78              42.03 23868.0 1135680.0    1.27     8.33      88.52            False
     cnn_lstm|aug|kalman_logit    cnn_lstm      aug kalman_logit     Kalman      68.32     63.11               65.04                51.08              44.36 23724.0 1037376.0    1.10     7.29      88.48            False
           transformer|aug|ema transformer      aug          ema non-Kalman      69.51     66.17               65.80                50.44              42.26 23868.0 1135680.0    1.27     8.33      88.46            False
                   cnn|aug|ema         cnn      aug          ema non-Kalman      68.22     62.52               63.19                44.29              39.50 23148.0 1500288.0    0.96     7.67      88.43            False
              cnn_lstm|aug|ema    cnn_lstm      aug          ema non-Kalman      68.52     62.91               65.41                52.59              44.57 23724.0 1037376.0    1.10     7.29      88.40            False
                 cnn|clean|hmm         cnn    clean          hmm non-Kalman      69.92     64.73               63.98                41.77              41.62 23148.0 1500288.0    1.03     5.20      88.39            False
                   cnn|aug|hmm         cnn      aug          hmm non-Kalman      69.02     63.31               63.61                45.28              39.47 23148.0 1500288.0    0.96     7.67      88.36            False
               cnn_lstm|aug|ma    cnn_lstm      aug           ma non-Kalman      67.94     62.65               64.73                51.44              44.34 23724.0 1037376.0    1.10     7.29      87.81            False
                    cnn|aug|ma         cnn      aug           ma non-Kalman      67.68     61.78               62.81                44.46              39.23 23148.0 1500288.0    0.96     7.67      87.72            False
            transformer|aug|ma transformer      aug           ma non-Kalman      69.17     65.93               65.45                50.20              41.98 23868.0 1135680.0    1.27     8.33      87.71            False
        cnn|clean|kalman_logit         cnn    clean kalman_logit     Kalman      68.76     62.54               64.08                45.52              41.30 23148.0 1500288.0    1.03     5.20      87.38            False
                 cnn|clean|ema         cnn    clean          ema non-Kalman      68.28     61.74               64.01                46.57              41.01 23148.0 1500288.0    1.03     5.20      87.01            False
               cnn|aug|kf_post         cnn      aug      kf_post     Kalman      65.83     62.65               62.35                48.17              37.60 23340.0 1500288.0    0.96    13.38      86.78            False
                  cnn|clean|ma         cnn    clean           ma non-Kalman      67.82     61.80               63.33                45.00              40.73 23148.0 1500288.0    1.03     5.20      86.35            False
         transformer|clean|ema transformer    clean          ema non-Kalman      59.89     55.69               53.92                37.03              32.70 23868.0 1135680.0    1.47     5.71      85.13            False
transformer|clean|kalman_logit transformer    clean kalman_logit     Kalman      60.13     56.04               53.68                35.79              32.80 23868.0 1135680.0    1.47     5.71      85.03            False
          transformer|clean|ma transformer    clean           ma non-Kalman      59.74     55.66               53.62                36.99              32.97 23868.0 1135680.0    1.47     5.71      84.91            False
             cnn|clean|kf_post         cnn    clean      kf_post     Kalman      66.44     61.69               60.68                42.52              38.38 23340.0 1500288.0    1.03     6.90      84.40            False
         transformer|clean|hmm transformer    clean          hmm non-Kalman      59.50     55.62               52.13                30.36              30.42 23868.0 1135680.0    1.47     5.71      84.14            False
                 cnn|aug|sigkf         cnn      aug        sigkf     Kalman      69.27     66.50               65.31                45.28              42.04 23148.0 1500288.0    0.96    21.98      83.77            False
            cnn_lstm|clean|hmm    cnn_lstm    clean          hmm non-Kalman      62.53     59.01               53.29                31.44              33.36 23724.0 1037376.0    1.06     3.80      83.69            False
   cnn_lstm|clean|kalman_logit    cnn_lstm    clean kalman_logit     Kalman      62.22     58.67               54.85                35.89              33.63 23724.0 1037376.0    1.06     3.80      83.69            False
            cnn_lstm|clean|ema    cnn_lstm    clean          ema non-Kalman      62.30     58.77               54.70                35.62              33.75 23724.0 1037376.0    1.06     3.80      83.38            False
                  cnn|aug|none         cnn      aug         none non-Kalman      64.57     60.20               58.84                37.25              37.23 23148.0 1500288.0    0.96     7.67      83.24            False
          cnn_lstm|aug|kf_post    cnn_lstm      aug      kf_post     Kalman      64.24     59.06               60.00                45.92              43.12 23820.0 1037376.0    1.10    38.91      83.22            False
       transformer|aug|kf_post transformer      aug      kf_post     Kalman      62.29     56.46               59.35                45.73              39.80 23964.0 1135680.0    1.27    38.29      83.06            False
             cnn_lstm|clean|ma    cnn_lstm    clean           ma non-Kalman      61.53     58.03               54.13                35.34              33.40 23724.0 1037376.0    1.06     3.80      82.91            False
         transformer|aug|sigkf transformer      aug        sigkf     Kalman      63.90     60.35               59.82                37.19              40.03 23868.0 1135680.0    1.27    23.94      82.36            False
     transformer|clean|kf_post transformer    clean      kf_post     Kalman      61.48     57.10               53.15                34.42              31.55 23964.0 1135680.0    1.47    31.13      81.97            False
          transformer|aug|none transformer      aug         none non-Kalman      65.94     63.00               60.78                40.07              39.66 23868.0 1135680.0    1.27     8.33      81.92            False
            cnn_lstm|aug|sigkf    cnn_lstm      aug        sigkf     Kalman      63.27     59.51               58.90                38.21              34.00 23724.0 1037376.0    1.10    20.52      81.68            False
             cnn_lstm|aug|none    cnn_lstm      aug         none non-Kalman      63.76     59.76               59.07                38.96              40.78 23724.0 1037376.0    1.10     7.29      81.44            False
                cnn|clean|none         cnn    clean         none non-Kalman      65.29     60.36               59.39                34.61              38.45 23148.0 1500288.0    1.03     5.20      81.40            False
        cnn_lstm|clean|kf_post    cnn_lstm    clean      kf_post     Kalman      61.20     54.67               51.31                22.79              33.68 23820.0 1037376.0    1.06    36.34      80.30            False
               cnn|clean|sigkf         cnn    clean        sigkf     Kalman      62.16     58.84               56.45                33.07              34.49 23148.0 1500288.0    1.03    23.14      80.23            False
          cnn_lstm|clean|sigkf    cnn_lstm    clean        sigkf     Kalman      62.28     58.16               56.48                30.41              38.74 23724.0 1037376.0    1.06    23.46      77.84            False
       transformer|clean|sigkf transformer    clean        sigkf     Kalman      56.43     52.04               51.53                27.77              30.98 23868.0 1135680.0    1.47    23.50      77.67            False
        transformer|clean|none transformer    clean         none non-Kalman      57.09     53.69               50.11                30.42              32.03 23868.0 1135680.0    1.47     5.71      77.60            False
           cnn_lstm|clean|none    cnn_lstm    clean         none non-Kalman      57.34     55.03               49.38                31.45              31.15 23724.0 1037376.0    1.06     3.80      76.02            False
```


## Best Kalman-family minus best non-Kalman candidate (validation-selected)

```
              kalman          non_kalman     condition  delta    lo    hi  significant
cnn|aug|kalman_logit transformer|aug|hmm         clean  -1.45 -5.56  1.28        False
cnn|aug|kalman_logit transformer|aug|hmm          awgn  -2.68 -4.90 -0.73         True
cnn|aug|kalman_logit transformer|aug|hmm         drift  -3.85 -7.46  0.31        False
cnn|aug|kalman_logit transformer|aug|hmm        spikes  -1.56 -4.66  0.33        False
cnn|aug|kalman_logit transformer|aug|hmm       dropout  -2.85 -7.16  1.20        False
cnn|aug|kalman_logit transformer|aug|hmm all_corrupted  -2.74 -6.05 -0.84         True
```


## Literature comparison

(not available: table_literature.csv missing)


## Tuned preprocessing parameters (validation subjects only)

```
{
 "butterworth": {
  "cutoff": 8.0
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
 }
}
```
