"""Noise-aware training of the feature-space Kalman variants.

The clean-trained pre-pool Kalman variants were brittle under corruption. Here every
model is instead trained on randomly corrupted data (no severity is ever given to the
model), with a matched corruption-trained CNN baseline, to test whether that brittleness
came from clean-only training and whether a noise-trained CNN closes the gap to Kalman.

Training corruption is applied to the stitched continuous stream (one corruption per run
of consecutive windows, 20% of runs left clean), redrawn every epoch. Selection score =
mean of clean and mixed-corruption validation accuracy. The augmentation family overlaps
the test corruption family (same four types, similar ranges): this is robust training
with known corruption types, not generalisation to unseen ones.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from kalmanhar import (config as cfg, data as D, kalman_layers as kf, metrics, models as M,
                       preprocess as pp, stream as S)

FIELDS = ["seed", "variant", "corruption", "severity", "subject", "accuracy", "macro_f1"]


def make_augment(X, run_id, p_clean=0.2):
    """Return augment(rng) -> corrupted copy of X (one random corruption per run)."""
    idxs = [np.flatnonzero(run_id == r) for r in np.unique(run_id)]

    def augment(rng):
        out = X.copy()
        for idx in idxs:
            if rng.random() < p_clean:
                continue
            kind = ("awgn", "drift", "spikes", "dropout")[int(rng.integers(0, 4))]
            sev = {"awgn": float(rng.uniform(0, 15)),
                   "drift": float(rng.uniform(.15, 1.25)),
                   "spikes": (float(rng.uniform(.002, .025)), float(rng.uniform(1, 4))),
                   "dropout": float(rng.uniform(.05, .3))}[kind]
            out[idx] = S.corrupt_stream(X[idx], np.zeros(len(idx), int), kind, sev, rng)
        return out
    return augment


def run_seed(seed, args, device):
    data, names, _ = D.load(seed)
    Xtr = data["train"][0]
    Xte, yte, ste = data["test"]
    Xv, yv, sv = data["val"]
    run_tr = S.find_runs(Xtr, data["train"][2])
    run_te = S.find_runs(Xte, ste)
    Xv_mix = S.corrupt_stream_mixed(Xv, S.find_runs(Xv, sv), seed)
    augment = make_augment(Xtr, run_tr)
    C, K = Xte.shape[-1], len(names)
    conditions = cfg.QUICK_CONDITIONS if args.quick else cfg.CONDITIONS
    corrupted = {c: S.corrupt_stream_cond(Xte, run_te, c[0], c[1], seed, i) for i, c in enumerate(conditions)}
    models, info, t0 = {}, {}, time.time()
    kw = dict(epochs=args.epochs, augment=augment, val_extra=Xv_mix)

    m, val = kf.fit_kf(kf.KFCNN(C, K, "none"), data, device, seed, tag="aug v0 cnn", **kw)
    models["aug_v0_cnn"] = lambda X, m=m: kf.predict(m, X, ste, device)
    print(f"  [seed {seed}] aug v0 val={val:.4f} ({time.time()-t0:.0f}s)", flush=True)

    prep = "kalman_adaptive"
    m, val = kf.fit_kf(kf.KFCNN(C, K, "none"), data, device, seed, tag="aug v1 signal", transform=lambda X: pp.apply(prep, X), **kw)
    models["aug_v1_signal_kalman_adaptive"] = lambda X, m=m: kf.predict(m, pp.apply(prep, X), ste, device)
    print(f"  [seed {seed}] aug v1 signal-level {prep} val={val:.4f} ({time.time()-t0:.0f}s)", flush=True)

    for place, mode in (("pre", "fixed"), ("pre", "adaptive"), ("post", "fixed"), ("post", "adaptive")):
        m, val = kf.fit_kf(kf.KFCNN(C, K, place, mode, learn=True), data, device, seed,
                           tag=f"aug {place}/{mode}", **kw)
        name = f"aug_v{2 if place == 'pre' else 3}_{place}_{mode}_e2e"
        models[name] = lambda X, m=m: kf.predict(m, X, ste, device)
        info[name] = {"val_score": val, "q_mean": float(m.log_q.detach().exp().mean()),
                      "alpha_mean": float(m.log_alpha.detach().exp().mean())}
        print(f"  [seed {seed}] aug {place}/{mode} val={val:.4f} ({time.time()-t0:.0f}s)", flush=True)

    rows = []
    for variant, fn in models.items():
        summary = {}
        for (kind, sev), Xc in corrupted.items():
            pred = fn(Xc)
            summary[(kind, sev)] = float(np.mean(pred == yte))
            for sid, acc, f1 in metrics.subject_metrics(yte, pred, ste, K):
                rows.append({"seed": seed, "variant": variant, "corruption": kind,
                             "severity": str(sev), "subject": sid, "accuracy": acc, "macro_f1": f1})
        sev3 = {k[0]: x for k, x in summary.items() if k[0] != "clean" and k[1] in (0.0, 1.5, (.03, 4.0), 0.30)}
        print(f"    {variant:32s} clean={summary.get(('clean', 0), float('nan')):.3f} severe: "
              + " ".join(f"{k}={x:.3f}" for k, x in sev3.items()), flush=True)
    return rows, info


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
    cfg.load_tuned(args.out_dir)
    for seed in args.seeds:
        path = os.path.join(args.out_dir, f"na_seed{seed}_subject.csv")
        if os.path.exists(path) and not args.force:
            print(f"seed {seed}: exists, skipping")
            continue
        rows, info = run_seed(seed, args, device)
        json.dump(info, open(os.path.join(args.out_dir, f"na_seed{seed}_params.json"), "w"), indent=2)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"seed {seed}: wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
