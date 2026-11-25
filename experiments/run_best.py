"""Search for the best robust pipeline, with and without Kalman filters (small networks).

For every backbone (small CNN, CNN-LSTM, Transformer) the candidates are
  none           network trained as is
  sigkf          adaptive Kalman filter on the input signal (trained on filtered data)
  kf_post        trained Kalman layer on the pooled embeddings across consecutive windows
  ema | ma | hmm | kalman_logit   training-free temporal stages on the logits (kalman_logit = Kalman
                 filter with the network's inference as the measurement)
each with two training regimes: clean data ("clean") or randomly corrupted data ("aug").

Every candidate gets a VALIDATION score (mean of clean and mixed-corruption accuracy on validation
subjects), used to pick the best pipeline without touching test subjects, plus test accuracy under
clean + 12 corruption conditions (stream-level corruption), and cost: parameters, MACs, training
time, CPU latency per window.

Requires ``KALMANHAR_SIZE=small``: the Transformer backbone has no full-size implementation, and
``main()`` exits otherwise.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from kalmanhar import (config as cfg, data as D, kalman_layers as kf, metrics, models as M,
                       preprocess as pp, small_models as sm, stream as S, temporal as T)
from experiments.run_noiseaware import make_augment

FIELDS = ["seed", "variant", "corruption", "severity", "subject", "accuracy", "macro_f1"]
PLUGINS = T.KINDS


@torch.no_grad()
def logits_of(model, X, device, batch=4096):
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        out.append(model.cnn(M.to_device(X[s:s + batch], device)).cpu().numpy())
    return np.concatenate(out)


def cpu_ms_per_window(backbone, channels, window, reps=100):
    net = backbone.to("cpu").eval()
    x = torch.randn(1, channels, window)
    torch.set_num_threads(1)
    with torch.no_grad():
        for _ in range(10):
            net(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            net(x)
    return 1000 * (time.perf_counter() - t0) / reps


def run_seed(seed, args, device):
    data, names, _ = D.load(seed)
    Xtr, ytr, str_ = data["train"]
    Xte, yte, ste = data["test"]
    Xv, yv, sv = data["val"]
    C, K, Tn = Xte.shape[-1], len(names), Xte.shape[1]
    run_tr, run_te = S.find_runs(Xtr, str_), S.find_runs(Xte, ste)
    Xv_mix = S.corrupt_stream_mixed(Xv, S.find_runs(Xv, sv), seed)
    augment = make_augment(Xtr, run_tr)
    conditions = cfg.QUICK_CONDITIONS if args.quick else cfg.CONDITIONS
    corrupted = {c: S.corrupt_stream_cond(Xte, run_te, c[0], c[1], seed, i) for i, c in enumerate(conditions)}
    hmm = T.estimate_hmm(ytr, str_, K)
    sig = lambda X: pp.apply("kalman_adaptive", X)                         # noqa: E731
    rows, cost = [], {}
    t_start = time.time()

    def record(name, pred_fn, extra):
        summary = {}
        for (kind, sev), Xc in corrupted.items():
            pred = pred_fn(Xc, ste)
            summary[(kind, sev)] = float(np.mean(pred == yte))
            for sid, acc, f1 in metrics.subject_metrics(yte, pred, ste, K):
                rows.append({"seed": seed, "variant": name, "corruption": kind,
                             "severity": str(sev), "subject": sid, "accuracy": acc, "macro_f1": f1})
        val = 0.5 * (np.mean(pred_fn(Xv, sv) == yv) + np.mean(pred_fn(Xv_mix, sv) == yv))
        cost[name] = {**extra, "val_score": float(val), "test_clean": summary.get(("clean", 0))}
        print(f"    {name:34s} val={val:.4f} test clean={summary.get(('clean', 0), float('nan')):.4f}", flush=True)

    for bb in args.backbones:
        for train in ("clean", "aug"):
            kw = dict(epochs=args.epochs, tag=f"best {bb}/{train}")
            if train == "aug":
                kw.update(augment=augment, val_extra=Xv_mix)
            # --- none (+ training-free temporal stages on its logits)
            t0 = time.time()
            m, _ = kf.fit_kf(kf.KFCNN(C, K, "none", backbone=bb), data, device, seed, **kw)
            base_cost = dict(params=sm.count_params(m.cnn) if cfg.SIZE == "small" else sum(p.numel() for p in m.cnn.parameters()),
                             macs=sm.count_macs(m.cnn, C, Tn), train_s=time.time() - t0,
                             cpu_ms=cpu_ms_per_window(m.cnn, C, Tn))
            m.to(device)
            Zv, Zvm = logits_of(m, Xv, device), logits_of(m, Xv_mix, device)
            record(f"{bb}|{train}|none", lambda X, g, m=m: logits_of(m, X, device).argmax(1), base_cost)
            for stage in PLUGINS:
                best = (-1.0, None)
                for p in T.GRIDS[stage]:
                    sc = 0.5 * (np.mean(T.apply_stage(stage, p, Zv, sv, hmm).argmax(1) == yv)
                                + np.mean(T.apply_stage(stage, p, Zvm, sv, hmm).argmax(1) == yv))
                    if sc > best[0]:
                        best = (sc, p)
                p = best[1]
                record(f"{bb}|{train}|{stage}",
                       lambda X, g, m=m, st=stage, p=p: T.apply_stage(st, p, logits_of(m, X, device), g, hmm).argmax(1),
                       {**base_cost, "chosen": str(p)})
            # --- signal-level Kalman
            t0 = time.time()
            m, _ = kf.fit_kf(kf.KFCNN(C, K, "none", backbone=bb), data, device, seed, transform=sig, **kw)
            record(f"{bb}|{train}|sigkf", lambda X, g, m=m: logits_of(m, sig(X), device).argmax(1),
                   {**base_cost, "train_s": time.time() - t0})
            # --- trained post-pool Kalman layer
            t0 = time.time()
            m, _ = kf.fit_kf(kf.KFCNN(C, K, "post", "adaptive", backbone=bb), data, device, seed, **kw)
            extra = dict(base_cost, params=base_cost["params"] + 2 * m.cnn.feat_dim, train_s=time.time() - t0)
            record(f"{bb}|{train}|kf_post", lambda X, g, m=m: kf.predict(m, X, g, device), extra)
            print(f"  [seed {seed}] {bb}/{train} done ({time.time()-t_start:.0f}s elapsed)", flush=True)
    return rows, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    ap.add_argument("--backbones", nargs="+", default=["cnn", "cnn_lstm", "transformer"])
    ap.add_argument("--epochs", type=int, default=cfg.TRAIN["epochs"])
    ap.add_argument("--quick", action="store_true", help="smoke test: one backbone, few epochs, reduced conditions")
    ap.add_argument("--out-dir", default=cfg.OUT_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.backbones = args.backbones[:1]
    if cfg.SIZE != "small":
        raise SystemExit("run_best needs the small models (KALMANHAR_SIZE=small): it includes the Transformer backbone")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    cfg.load_tuned(args.out_dir)
    for seed in args.seeds:
        path = os.path.join(args.out_dir, f"best_seed{seed}_subject.csv")
        if os.path.exists(path) and not args.force:
            print(f"seed {seed}: exists, skipping")
            continue
        rows, cost = run_seed(seed, args, device)
        json.dump(cost, open(os.path.join(args.out_dir, f"best_seed{seed}_cost.json"), "w"), indent=1)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"seed {seed}: wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
