# Kaggle stress-study runs

The saved outputs used by the paper are in `results_kaggle/chain/stress/`. The retained notebooks can rerun the model jobs:

- `stress_gpu/` — ResNet, InceptionTime, and DeepConvLSTM across the four datasets.
- `stress_rf/` — Random Forest jobs.

The notebooks need internet access, the appropriate Kaggle accelerator, a private `kalman-har-code-bundle` dataset containing a Git bundle, and the datasets downloaded into the Kaggle working directory. They are pinned to experiment commit `658791478882de07e569d2968c4e8160b24cf47e`. To run a later source revision, publish an updated private code bundle and set `COMMIT` to a full commit hash available in that bundle.

The GPU notebook schedules jobs against its session budget. The Random Forest notebook runs its jobs separately. Outputs are written to `results_stress/`; merge the completed dataset folders into `results_kaggle/chain/stress/results_stress/` before running the analysis commands in the repository README.

Downloaded datasets and model checkpoints are not included in this branch. Do not upload Kaggle tokens or private data in a code bundle.
