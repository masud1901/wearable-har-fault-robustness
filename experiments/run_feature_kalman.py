"""Feature-space Kalman variants vs signal-level Kalman, on stream-level corruption.

Variants (all 1D-CNN; trunk width follows cfg.SIZE (96 for the default small CNN, 128 for the
full CNN); 32 time steps for 128-sample windows, 16 for WISDM's 64-sample windows):
  v0_cnn                       no Kalman (clean-trained baseline)
  v1_signal_kalman_{fixed,adaptive}   Kalman on the raw signal -> CNN trained on that preprocessing
  v2_pre_{fixed,adaptive}_{plugin,e2e}   Kalman along time on the pre-pool feature map
  v3_post_{fixed,adaptive}_{plugin,e2e}  Kalman across consecutive windows on the pooled vector
plugin = trained v0 CNN, Kalman scalars (q, alpha) tuned on validation subjects only.
e2e    = Kalman layer inside the network, trained end-to-end on clean data.
"""
import argparse
import copy
import csv
import itertools
import json
import os
import time

import numpy as np
import torch

from kalmanhar import (config as cfg, data as D, kalman_layers as kf, metrics, models as M,
                       preprocess as pp, stream as S)

FIELDS = ["seed", "variant", "corruption", "severity", "subject", "accuracy", "macro_f1"]
Q_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
ALPHA_GRID = [0.3, 1.0, 3.0, 10.0]


def tune_plugin(base_cnn_state, place, mode, data, Xv_mix, device, C, K):
    """Pick (q, alpha) on validation subjects: mean of clean and mixed-corrupted accuracy."""
    Xv, yv, sv = data["val"]
    best = (-1.0, None)
    for q, alpha in itertools.product(Q_GRID, ALPHA_GRID if mode == "adaptive" else [1.0]):
        m = kf.KFCNN(C, K, place, mode, learn=False).to(device)
        m.cnn.load_state_dict(base_cnn_state)
        m.fit_ref(data["train"][0], device)
        m.set_scalars(q, alpha)
        score = 0.5 * (np.mean(kf.predict(m, Xv, sv, device) == yv)
                       + np.mean(kf.predict(m, Xv_mix, sv, device) == yv))
        mark = ""
        if score > best[0]:
            best, mark = (float(score), {"q": q, "alpha": alpha}), " *best"
        print(f"      tune {place}/{mode:8s} q={q:<5} alpha={alpha:<5} val_score={score:.4f}{mark}", flush=True)
    return best


def run_seed(seed, args, device):
    data, names, _ = D.load(seed)
    Xte, yte, ste = data["test"]
    run_te = S.find_runs(Xte, ste)
    run_va = S.find_runs(data["val"][0], data["val"][2])
    Xv_mix = S.corrupt_stream_mixed(data["val"][0], run_va, seed)
    C, K = Xte.shape[-1], len(names)
    conditions = cfg.QUICK_CONDITIONS if args.quick else cfg.CONDITIONS
    corrupted = {c: S.corrupt_stream_cond(Xte, run_te, c[0], c[1], seed, i) for i, c in enumerate(conditions)}
    models = {}                                       # name -> (predict_fn)
    info = {}
    t0 = time.time()

    def stamp(msg):
        print(f"  [seed {seed}] {msg} ({time.time()-t0:.0f}s)", flush=True)

    # v0 baseline (clean-trained)
    v0, v0_val = kf.fit_kf(kf.KFCNN(C, K, "none"), data, device, seed, epochs=args.epochs, tag="v0 cnn")
    models["v0_cnn"] = lambda X, m=v0: kf.predict(m, X, ste, device)
    stamp(f"v0 val={v0_val:.4f}")

    # v1 signal-level Kalman (matched: train on P(clean))
    for mode in ("fixed", "adaptive"):
        prep = f"kalman_{mode}"
        d = {"train": (pp.apply(prep, data["train"][0]), data["train"][1]),
             "val": (pp.apply(prep, data["val"][0]), data["val"][1])}
        print(f"      training v1 signal-level {prep} CNN ...", flush=True)
        torch.manual_seed(seed)
        m, v1val = M.fit_torch(M.build_torch("cnn", C, K), d, device, seed, epochs=args.epochs, tag=f"v1 signal {prep}")
        print(f"      v1 {prep} best val_acc={v1val:.4f}", flush=True)
        models[f"v1_signal_{prep}"] = lambda X, m=m, prep=prep: M.predict(m, pp.apply(prep, X), device)
    stamp("v1 done")

    # plug-in variants on the v0 weights
    base_state = copy.deepcopy(v0.cnn.state_dict())
    for place, mode in itertools.product(("pre", "post"), ("fixed", "adaptive")):
        score, params = tune_plugin(base_state, place, mode, data, Xv_mix, device, C, K)
        m = kf.KFCNN(C, K, place, mode, learn=False).to(device)
        m.cnn.load_state_dict(base_state)
        m.fit_ref(data["train"][0], device)
        m.set_scalars(**params)
        models[f"v{2 if place == 'pre' else 3}_{place}_{mode}_plugin"] = \
            lambda X, m=m: kf.predict(m, X, ste, device)
        info[f"{place}_{mode}"] = {**params, "val_score": score}
    stamp(f"plug-in tuned {info}")

    # end-to-end variants
    for place, mode in itertools.product(("pre", "post"), ("fixed", "adaptive")):
        m, val = kf.fit_kf(kf.KFCNN(C, K, place, mode, learn=True), data, device, seed,
                         epochs=args.epochs, tag=f"e2e {place}/{mode}")
        models[f"v{2 if place == 'pre' else 3}_{place}_{mode}_e2e"] = lambda X, m=m: kf.predict(m, X, ste, device)
        info[f"e2e_{place}_{mode}"] = {"val_acc": val, "q_mean": float(m.log_q.detach().exp().mean()),
                                       "alpha_mean": float(m.log_alpha.detach().exp().mean())}
        stamp(f"e2e {place}/{mode} val={val:.4f}")

    rows = []
    print(f"  [seed {seed}] evaluating {len(models)} variants x {len(corrupted)} conditions on the test subjects", flush=True)
    for variant, fn in models.items():
        summary = {}
        for (kind, sev), Xc in corrupted.items():
            pred = fn(Xc)
            summary[(kind, sev)] = float(np.mean(pred == yte))
            for sid, acc, f1 in metrics.subject_metrics(yte, pred, ste, K):
                rows.append({"seed": seed, "variant": variant, "corruption": kind,
                             "severity": str(sev), "subject": sid, "accuracy": acc, "macro_f1": f1})
        sev3 = {k[0]: v for k, v in summary.items() if k[0] != "clean" and (k[1] in (0.0, 1.5, (.03, 4.0), 0.30))}
        print(f"    {variant:28s} clean={summary.get(('clean', 0), float('nan')):.3f}  severe: "
              + " ".join(f"{k}={v:.3f}" for k, v in sev3.items()), flush=True)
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
        path = os.path.join(args.out_dir, f"fk_seed{seed}_subject.csv")
        if os.path.exists(path) and not args.force:
            print(f"seed {seed}: exists, skipping")
            continue
        rows, info = run_seed(seed, args, device)
        json.dump(info, open(os.path.join(args.out_dir, f"fk_seed{seed}_params.json"), "w"), indent=2)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"seed {seed}: wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
