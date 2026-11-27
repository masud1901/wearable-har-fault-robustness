"""Held-out corruption: does corruption augmentation still help on a corruption type it never saw?

The augmented models in run_noiseaware.py are trained on the same four corruption types they are
tested on. Here each augmented CNN is trained on three types and tested on the fourth
(leave one corruption out). The held-out type is also excluded from the validation set used to
pick the best epoch, so nothing about it is seen before testing.

Models per seed (all the same small CNN):
  clean            trained on clean data
  clean_sigkf      trained and tested on adaptive-Kalman-filtered input (the strongest signal filter)
  aug_all          augmentation with all four corruption types (as in run_noiseaware.py)
  aug_wo_<kind>    augmentation with every type except <kind>; four models

Every model is tested on clean data and all 12 corrupted conditions, with the same corrupted test
streams as the other stream-level experiments.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from kalmanhar import config as cfg, data as D, kalman_layers as kf, metrics, preprocess as pp, stream as S

FIELDS = ["seed", "variant", "corruption", "severity", "subject", "accuracy", "macro_f1"]
KINDS = ("awgn", "drift", "spikes", "dropout")
MIXED_SPECS = {"awgn": 5.0, "drift": 0.75, "spikes": (.01, 3.0), "dropout": 0.15}   # as stream.corrupt_stream_mixed


def draw_severity(kind, rng):
    return {"awgn": lambda: float(rng.uniform(0, 15)),
            "drift": lambda: float(rng.uniform(.15, 1.25)),
            "spikes": lambda: (float(rng.uniform(.002, .025)), float(rng.uniform(1, 4))),
            "dropout": lambda: float(rng.uniform(.05, .3))}[kind]()


def make_augment(X, run_id, kinds, p_clean=0.2):
    """augment(rng) -> corrupted copy of X: one random corruption from `kinds` per run of windows."""
    idxs = [np.flatnonzero(run_id == r) for r in np.unique(run_id)]

    def augment(rng):
        out = X.copy()
        for idx in idxs:
            if rng.random() < p_clean:
                continue
            kind = kinds[int(rng.integers(0, len(kinds)))]
            out[idx] = S.corrupt_stream(X[idx], np.zeros(len(idx), int), kind, draw_severity(kind, rng), rng)
        return out
    return augment


def mixed_validation(X, run_id, seed, kinds):
    """Mid-severity mixture over `kinds` only (one kind per run, round robin)."""
    rng = np.random.default_rng([40000, int(seed)])
    out = X.copy()
    for k, r in enumerate(np.unique(run_id)):
        sel = run_id == r
        kind = kinds[k % len(kinds)]
        out[sel] = S.corrupt_stream(X[sel], np.zeros(sel.sum(), int), kind, MIXED_SPECS[kind], rng)
    return out


def load_tuned_strict(out_dir):
    """Per-dataset tuned filter parameters: <out_dir>/tuned_params.json, else configs/tuned/<dataset>.json."""
    for path in (os.path.join(out_dir, "tuned_params.json"),
                 os.path.join(cfg.ROOT, "configs", "tuned", f"{cfg.DATASET}.json")):
        if os.path.exists(path):
            with open(path) as f:
                for name, p in json.load(f)["best"].items():
                    cfg.PREP_PARAMS[name].update(p)
            return path
    raise SystemExit(f"no tuned parameters for {cfg.DATASET}: run experiments.tune_preprocess first")


def run_seed(seed, args, device):
    data, names, _ = D.load(seed)
    Xtr = data["train"][0]
    Xte, yte, ste = data["test"]
    Xv, _, sv = data["val"]
    run_tr, run_v = S.find_runs(Xtr, data["train"][2]), S.find_runs(Xv, sv)
    run_te = S.find_runs(Xte, ste)
    C, K = Xte.shape[-1], len(names)
    conditions = cfg.QUICK_CONDITIONS if args.quick else cfg.CONDITIONS
    corrupted = {c: S.corrupt_stream_cond(Xte, run_te, c[0], c[1], seed, i) for i, c in enumerate(conditions)}
    models, t0 = {}, time.time()

    m, _ = kf.fit_kf(kf.KFCNN(C, K, "none"), data, device, seed, epochs=args.epochs, tag="clean cnn")
    models["clean"] = lambda X, m=m: kf.predict(m, X, ste, device)
    prep = "kalman_adaptive"
    m, _ = kf.fit_kf(kf.KFCNN(C, K, "none"), data, device, seed, epochs=args.epochs, tag="clean cnn + signal kf",
                     transform=lambda X: pp.apply(prep, X))
    models["clean_sigkf"] = lambda X, m=m: kf.predict(m, pp.apply(prep, X), ste, device)
    print(f"  [seed {seed}] clean models done ({time.time()-t0:.0f}s)", flush=True)

    for held in (None,) + KINDS:
        kinds = tuple(k for k in KINDS if k != held)
        name = "aug_all" if held is None else f"aug_wo_{held}"
        m, val = kf.fit_kf(kf.KFCNN(C, K, "none"), data, device, seed, epochs=args.epochs, tag=name,
                           augment=make_augment(Xtr, run_tr, kinds),
                           val_extra=mixed_validation(Xv, run_v, seed, kinds))
        models[name] = lambda X, m=m: kf.predict(m, X, ste, device)
        print(f"  [seed {seed}] {name} val={val:.4f} ({time.time()-t0:.0f}s)", flush=True)

    rows = []
    for variant, fn in models.items():
        severe = {}
        for (kind, sev), Xc in corrupted.items():
            pred = fn(Xc)
            if kind == "clean" or sev == cfg.SEVERITIES[kind][-1]:
                severe[kind] = float(np.mean(pred == yte))
            for sid, acc, f1 in metrics.subject_metrics(yte, pred, ste, K):
                rows.append({"seed": seed, "variant": variant, "corruption": kind,
                             "severity": str(sev), "subject": sid, "accuracy": acc, "macro_f1": f1})
        print(f"    {variant:16s} " + " ".join(f"{k}={x:.3f}" for k, x in severe.items()), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    ap.add_argument("--epochs", type=int, default=cfg.TRAIN["epochs"])
    ap.add_argument("--quick", action="store_true", help="smoke test: clean + severe level of each corruption")
    ap.add_argument("--out-dir", default=cfg.OUT_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    print("tuned parameters:", load_tuned_strict(args.out_dir), flush=True)
    for seed in args.seeds:
        path = os.path.join(args.out_dir, f"ho_seed{seed}_subject.csv")
        if os.path.exists(path) and not args.force:
            print(f"seed {seed}: exists, skipping")
            continue
        rows = run_seed(seed, args, device)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"seed {seed}: wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
