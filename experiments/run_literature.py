"""Final-fit benchmark on the official UCI-HAR split, for comparison with published numbers.

Our grid trains on 15 of the 21 official training subjects (6 are held out for validation). Published results train on
all training subjects and report pooled window-level accuracy on the 2,947 official test
windows. Here each model is refit on all 21 official training subjects (neural epoch count
= best epoch of the matching validation run, clipped to [10, 30]) and scored on the 9 official
test subjects, reporting both pooled accuracy (the published metric) and our subject-averaged
accuracy. An RBF one-vs-rest SVM on the official 561 hand-crafted UCI features is a pipeline
benchmark (hyper-parameters by subject-grouped CV on the training subjects).
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from kalmanhar import config as cfg, data as D, metrics, models as M

FIELDS = ["seed", "model", "epochs", "pooled_accuracy", "subject_accuracy", "subject_macro_f1"]


def score(pred, y, subject, K):
    acc, f1 = metrics.classification_metrics(y, pred, subject, K)
    return float(np.mean(pred == y)), acc, f1


def run_models(seed, device):
    val_data, names, _ = D.load(seed)
    full, _ = D.load_official_split()
    Xtr, ytr, _ = full["train"]
    Xte, yte, ste = full["test"]
    C, K = Xte.shape[-1], len(names)
    rows = []
    rf = M.fit_rf(Xtr, ytr, seed)
    p, a, f = score(M.predict_any(rf, Xte, device), yte, ste, K)
    rows.append(dict(seed=seed, model="rf", epochs=0, pooled_accuracy=p, subject_accuracy=a, subject_macro_f1=f))
    print(f"  [seed {seed}] rf pooled={p:.4f} subject-avg={a:.4f}", flush=True)
    for name in ("cnn", "cnn_lstm"):
        print(f"  [seed {seed}] {name}: step 1/2 find the best epoch count on the validation split", flush=True)
        val_model, _ = M.fit_torch(M.build_torch(name, C, K), val_data, device, seed, tag=f"lit s{seed} {name}")
        print(f"  [seed {seed}] {name}: step 2/2 refit on all 21 training subjects", flush=True)
        epochs = int(np.clip(val_model.best_epoch, 10, 30))
        model = M.train_fixed(M.build_torch(name, C, K), Xtr, ytr, device, seed, epochs)
        p, a, f = score(M.predict_any(model, Xte, device), yte, ste, K)
        rows.append(dict(seed=seed, model=name, epochs=epochs, pooled_accuracy=p, subject_accuracy=a, subject_macro_f1=f))
        print(f"  [seed {seed}] {name} epochs={epochs} pooled={p:.4f} subject-avg={a:.4f}", flush=True)
    return rows


def run_svm(out_dir):
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    root = cfg.UCI_ROOT
    load = lambda s: (np.loadtxt(os.path.join(root, s, f"X_{s}.txt")),
                      np.loadtxt(os.path.join(root, s, f"y_{s}.txt")).astype(int) - 1,
                      np.loadtxt(os.path.join(root, s, f"subject_{s}.txt")).astype(int))
    Xtr, ytr, str_ = load("train")
    Xte, yte, ste = load("test")
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    t0 = time.time()
    print("  SVM on 561 official features: 3x3 grid, 5 subject-grouped folds (a few minutes, silent between lines)", flush=True)
    gs = GridSearchCV(OneVsRestClassifier(SVC(kernel="rbf")),
                      {"estimator__C": [1, 10, 100], "estimator__gamma": [1e-4, 1e-3, 1e-2]},
                      cv=GroupKFold(5), n_jobs=-1, verbose=2)
    gs.fit(Xtr, ytr, groups=str_)
    pred = gs.predict(Xte)
    p, a, f = score(pred, yte, ste, 6)
    res = {"model": "svm_561_features", "params": {k: float(v) for k, v in gs.best_params_.items()},
           "pooled_accuracy": p, "subject_accuracy": a, "subject_macro_f1": f, "seconds": time.time() - t0}
    print(f"  svm561 {res['params']} pooled={p:.4f} subject-avg={a:.4f} ({res['seconds']:.0f}s)", flush=True)
    json.dump(res, open(os.path.join(out_dir, "lit_svm561.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    ap.add_argument("--out-dir", default=cfg.OUT_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-svm", action="store_true")
    ap.add_argument("--svm-only", action="store_true", help="run only the 561-feature SVM benchmark")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    if args.svm_only:
        run_svm(args.out_dir)
        return
    if not args.skip_svm and (args.force or not os.path.exists(os.path.join(args.out_dir, "lit_svm561.json"))):
        run_svm(args.out_dir)
    for seed in args.seeds:
        path = os.path.join(args.out_dir, f"lit_seed{seed}_models.csv")
        if os.path.exists(path) and not args.force:
            print(f"seed {seed}: exists, skipping")
            continue
        rows = run_models(seed, device)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
