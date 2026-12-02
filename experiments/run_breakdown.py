"""Dense stress test: where does a sensor classifier break, and do label free scores warn? (exploratory)

For each seed: train a model per (backbone, regime) on one dataset, then evaluate it on the clean test
recordings and on four faults at nine severities each. Everything is stored per *batch* = one test subject
under one condition: accuracy and the label free scores of kalmanhar/warn.py. Corrupted test data are
identical for all models and seeds (random state depends on the condition only), so that predictions of
different seeds can be compared (disagreement score).

    KALMANHAR_DATASET=uci_har python3 -m experiments.run_breakdown --out-dir results_breakdown

Each (seed, model) is one job with its own files, so a stopped session keeps every finished job.
Outputs per dataset (<out-dir>/<dataset>/, names end in _<model>): bd_seed<s>.csv (one row per batch), preds_seed<s>.npz (window
predictions per condition and model), refs_seed<s>.json (alarm thresholds and
validation accuracy), ckpt_seed<s>_<model>_<regime>.pt (model weights; .joblib
for the forest). The forest (rf) has no embeddings, so its mahal, frechet and oracle scores are empty or NaN.
"""
import argparse
import csv
import json
import os
import time

import joblib
import numpy as np
import torch

from experiments.run_heldout import KINDS, make_augment, mixed_validation
from kalmanhar import config as cfg, data as D, features as F, kalman_layers as kf, models, stream as S, warn as W

# nine severities per fault, mild to extreme; the earlier study's three levels are among them
GRIDS = {
    "awgn": [30.0, 20.0, 15.0, 10.0, 5.0, 2.5, 0.0, -2.5, -5.0],                       # SNR in dB
    "drift": [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0],                          # amplitude
    "spikes": [(.001, 2.0), (.002, 2.0), (.005, 3.0), (.01, 3.0), (.02, 4.0),
               (.03, 4.0), (.05, 5.0), (.08, 5.0), (.12, 6.0)],                        # (rate, magnitude)
    "dropout": [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6],                       # fraction lost
}
# backbone -> (epochs, lr, weight decay), all with Adam. Our own shared budget, NOT the training recipes of the
# InceptionTime or DeepConvLSTM papers; the architectures follow the papers.
RECIPES = {"resnet": (30, 1e-3, 1e-4), "inception": (30, 1e-3, 1e-4), "deepconvlstm": (30, 1e-3, 0.0),
           "cnn": (15, 2e-3, 0.0)}
# the non-deep reference: Random Forest on hand-crafted features (kalmanhar/features.py). A forest has no epochs, so
# the augmented regime trains on this many independently corrupted copies of the training windows, stacked.
RF_AUG_COPIES = 4
FIELDS = ["dataset", "seed", "model", "regime", "fault", "sev_idx", "severity", "subject", "n",
          "accuracy", "msp", "atc", "mahal", "frechet", "oracle"]


def conditions(stride=1):
    conds = [("clean", 0, 0.0)]
    for kind, grid in GRIDS.items():
        conds += [(kind, i + 1, v) for i, v in enumerate(grid) if (i % stride == 0 or i == len(grid) - 1)]
    return conds


def train_one(name, regime, data, runs, seed, device, epochs_override, quick, n_classes):
    epochs, lr, wd = RECIPES[name]
    epochs = 2 if quick else (epochs_override or epochs)
    X = data["train"][0]
    model = kf.KFCNN(X.shape[-1], n_classes, "none", backbone=name)
    kw = {}
    if regime == "aug":
        run_tr, run_v = runs["train"], runs["val"]
        kw = dict(augment=make_augment(X, run_tr, KINDS),
                  val_extra=mixed_validation(data["val"][0], run_v, seed, KINDS))
    model, val = kf.fit_kf(model, data, device, seed, epochs=epochs, lr=lr, weight_decay=wd,
                           tag=f"{name}/{regime}", **kw)
    return model, val


def train_rf(regime, data, runs, seed, n_trees=300, copies=RF_AUG_COPIES):
    X, y = data["train"][0], data["train"][1]
    if regime == "aug":
        augment = make_augment(X, runs["train"], KINDS)
        rng = np.random.default_rng(seed + 1000)
        X, y = np.concatenate([augment(rng) for _ in range(copies)]), np.tile(y, copies)
    model = models.fit_rf(X, y, seed, n_estimators=n_trees)
    return model, float(np.mean(rf_outputs(model, data["val"][0])[1].argmax(1) == data["val"][1]))


def rf_outputs(model, X, classes=None):
    """-> (None, log probabilities); the softmax of a log probability is the probability itself."""
    p = model.predict_proba(F.extract(X))
    full = np.zeros((len(X), classes or int(model.classes_.max()) + 1))
    full[:, model.classes_] = p                                   # a class absent from training stays at zero
    return None, np.log(full + 1e-12)


def outputs(model, X, device, classes):
    """Embeddings (None for the forest) and logits of any model."""
    if hasattr(model, "predict_proba"):
        return rf_outputs(model, X, classes)
    return W.embed_logits(model, X, device)


def run_seed(seed, args, device, out):
    data, names, _ = D.load(seed)
    Xtr, ytr, st = data["train"]
    Xv, yv, sv = data["val"]
    Xte, yte, ste = data["test"]
    runs = {"train": S.find_runs(Xtr, st), "val": S.find_runs(Xv, sv)}
    run_te = S.find_runs(Xte, ste)
    subjects = np.unique(ste)
    batch_size = int(np.median([np.sum(ste == s) for s in subjects]))
    conds = conditions(1 if not args.quick else 4)
    t0 = time.time()

    trained = {}
    for name in args.models:
        for regime in args.regimes:
            path = os.path.join(out, f"ckpt_seed{seed}_{name}_{regime}")
            if name == "rf":
                model, val = train_rf(regime, data, runs, seed, n_trees=20 if args.quick else 300)
                joblib.dump(model, path + ".joblib", compress=3)
                Etr = None
            else:
                model, val = train_one(name, regime, data, runs, seed, device, args.epochs, args.quick, len(names))
                torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, backbone=name,
                                regime=regime, seed=seed, dataset=cfg.DATASET, channels=Xtr.shape[-1],
                                classes=list(names), val_acc=float(val)), path + ".pt")
                Etr, _ = W.embed_logits(model, Xtr, device)
            Ev, Lv = outputs(model, Xv, device, len(names))
            ref = W.Reference(Etr, ytr, Ev, Lv, yv)
            thr = W.calibrate(ref, Ev, Lv, sv, batch_size, seed=seed)
            trained[(name, regime)] = dict(model=model, ref=ref, thr=thr, val=float(val), atc_t=ref.atc_t)
            print(f"  [seed {seed}] {name}/{regime}: val acc {val:.4f}, thresholds "
                  + " ".join(f"{k}={v:.3g}" for k, v in thr.items()) + f" ({time.time() - t0:.0f}s)", flush=True)

    rows, preds, clean_emb = [], {k: [] for k in trained}, {}
    for ci, (kind, sev_idx, sev) in enumerate(conds):
        rng = np.random.default_rng([31000, ci])                 # same corrupted data for every model and seed
        Xc = Xte if kind == "clean" else S.corrupt_stream(Xte, run_te, kind, sev, rng)
        for key, t in trained.items():
            E, L = outputs(t["model"], Xc, device, len(names))
            pred = L.argmax(1)
            if kind == "clean":
                clean_emb[key] = E
            preds[key].append(pred.astype(np.int8))
            for sid in subjects:
                m = ste == sid
                sc = W.score_batch(t["ref"], None if E is None else E[m], L[m],
                                   E_clean=None if E is None else clean_emb[key][m])
                rows.append(dict(dataset=cfg.DATASET, seed=seed, model=key[0], regime=key[1], fault=kind,
                                 sev_idx=sev_idx, severity=str(sev), subject=int(sid), n=int(m.sum()),
                                 accuracy=float(np.mean(pred[m] == yte[m])), **{k: sc.get(k, "") for k in
                                                                               ("msp", "atc", "mahal", "frechet", "oracle")}))
        if ci % 6 == 0:
            print(f"  [seed {seed}] condition {ci + 1}/{len(conds)} ({kind} {sev}) ({time.time() - t0:.0f}s)", flush=True)
    return rows, preds, trained, conds, yte, ste, sv


def run_job(seed, name, args, device, out):
    """One (seed, model) unit: train both regimes, evaluate every condition, write its three files."""
    tag = f"seed{seed}_{name}"
    one = argparse.Namespace(**{**vars(args), "models": [name]})
    rows, preds, trained, conds, yte, ste, sv = run_seed(seed, one, device, out)
    np.savez_compressed(os.path.join(out, f"preds_{tag}.npz"), y=yte, subject=ste,
                        cond=np.array([f"{k}|{i}|{v}" for k, i, v in conds]),
                        **{f"{k[0]}__{k[1]}": np.stack(v) for k, v in preds.items()})
    json.dump({f"{k[0]}__{k[1]}": dict(thresholds=t["thr"], val_acc=t["val"], atc_t=t["atc_t"],
                                       n_val_subjects=len(np.unique(sv)))
               for k, t in trained.items()}, open(os.path.join(out, f"refs_{tag}.json"), "w"), indent=1)
    # the CSV is written last: its presence marks the job as complete
    with open(os.path.join(out, f"bd_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{tag}: wrote {len(rows)} rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=["resnet", "inception", "deepconvlstm", "rf"],
                    choices=list(RECIPES) + ["rf"])
    ap.add_argument("--regimes", nargs="+", default=["clean", "aug"], choices=["clean", "aug"])
    ap.add_argument("--epochs", type=int, default=None, help="override the per model default")
    ap.add_argument("--out-dir", default="results_breakdown")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 epochs, every 4th severity")
    args = ap.parse_args()
    seeds = args.seeds if args.seeds is not None else (cfg.SEEDS if cfg.DATASET == "uci_har" else cfg.SEEDS[:3])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(args.out_dir, cfg.DATASET)
    os.makedirs(out, exist_ok=True)
    for seed in seeds:
        for name in args.models:
            if os.path.exists(os.path.join(out, f"bd_seed{seed}_{name}.csv")):
                print(f"seed {seed} {name}: exists, skipping")
                continue
            t0 = time.time()
            run_job(seed, name, args, device, out)
            print(f"== job {cfg.DATASET} seed {seed} {name} took {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
