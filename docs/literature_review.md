# Related-work notes for the stress-test paper

These notes correspond to the related-work section in `paper/main.tex`; the bibliography is `paper/references.bib`. Most newer entries were checked against title, author, abstract, or venue metadata rather than full text. Verify claim-to-source fit before submission.

| Source | Claim used | Relation to the study |
|---|---|---|
| `mohammed2017` | Motion artifacts can reduce F1; a vanilla Kalman filter may underperform the noisy signal for locomotion. | Filtering is not automatically beneficial. |
| `xaviar2024centaur`, `fan2026mcstn`, `liu2024wavelet`, `hamadameen2026` | Methods for noisy or missing wearable-sensor data. | Prior defenses; this study maps failure severity. |
| `um2017`, `iwana2021`, `salunkhe2024` | Data augmentation for time-series or wearable data. | Context for the augmented-training condition. |
| `turdalyuly2026` | Cross-dataset benchmark with synthetic perturbations; the draft says it omits calibration drift and intermittent failures. | Closest recent benchmark; confirm this scope claim from the full paper. |
| `banos2014`, `stisen2015`, `tang2026` | Sensor-placement, device, and handling shifts. | Context for interpreting PAMAP2. |
| `hendrycks2019`, `mintun2021` | Graded corruption benchmarks and the relation between augmentation and test corruptions. | Evaluation-design precedent. |
| `tian2021`, `benz2021`, `medi2024` | Class-wise robustness analyses, mainly in image classification. | Class-specific errors are established, not a novelty claim. |
| `hein2019` | High-confidence predictions away from training data. | Context for prediction behavior under extreme faults. |

This was a limited search. The paper does not claim to be the first to study sensor faults, and this note is not a systematic review.
