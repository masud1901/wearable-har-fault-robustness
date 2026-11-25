"""Moving-average control for the post-pool Kalman result.

A clean-trained v0 CNN is smoothed across consecutive windows of each subject stream
WITHOUT any Kalman filter or training:
  ctrl_prob_ema  : causal EMA of softmax probabilities
  ctrl_prob_ma   : causal moving average of probabilities over the last w windows
  ctrl_feat_ema  : causal EMA of the pooled feature (`feat_dim`; 96 for the default small CNN, 128 for the full CNN) before the head
Smoothing strength is tuned on validation subjects only (mean of clean and mixed-
corruption accuracy). Same stream-corrupted test sets as run_feature_kalman.
If these match V3 (post-pool Kalman), the gain is generic temporal smoothing.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from scipy.signal import lfilter

from kalmanhar import config as cfg, data as D, kalman_layers as kf, metrics, stream as S

FIELDS = ["seed", "variant", "corruption", "severity", "subject", "accuracy", "macro_f1"]
LAMBDAS = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95]
WINDOWS = [2, 3, 5, 8, 12]


def ema(x, lam):
    """Causal EMA along axis 0, initialised at x[0]."""
    if lam == 0:
        return x
    zi = (lam * x[0])[None]
    return lfilter([1 - lam], [1, -lam], x, axis=0, zi=zi)[0]


def causal_ma(x, w):
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - w)
    return (c[idx] - c[lo]) / (idx - lo)[:, None]


@torch.no_grad()
def pooled(model, X, device, batch=1024):
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(X[s:s + batch].transpose(0, 2, 1)).to(device)
        out.append(model.cnn.pool(model.cnn.trunk(xb)).squeeze(-1).cpu().numpy())
    return np.concatenate(out)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def predict_variant(variant, param, H, W, b, subject):
    """H: pooled feats (N, feat_dim). Returns predicted labels."""
    pred = np.empty(len(H), dtype=np.int64)
    for s in np.unique(subject):
        idx = np.flatnonzero(subject == s)
        h = H[idx]
        if variant == "ctrl_v0":
            p = softmax(h @ W.T + b)
        elif variant == "ctrl_prob_ema":
            p = ema(softmax(h @ W.T + b), param)
        elif variant == "ctrl_prob_ma":
            p = causal_ma(softmax(h @ W.T + b), param)
        elif variant == "ctrl_feat_ema":
            p = softmax(ema(h, param) @ W.T + b)
        pred[idx] = p.argmax(1)
    return pred


def run_seed(seed, args, device):
    data, names, _ = D.load(seed)
    Xte, yte, ste = data["test"]
    Xv, yv, sv = data["val"]
    run_te = S.find_runs(Xte, ste)
    run_va = S.find_runs(Xv, sv)
    Xv_mix = S.corrupt_stream_mixed(Xv, run_va, seed)
    C, K = Xte.shape[-1], len(names)
    t0 = time.time()
    v0, val = kf.fit_kf(kf.KFCNN(C, K, "none"), data, device, seed, epochs=args.epochs, tag="ctrl v0 cnn")
    W = v0.cnn.head.weight.detach().cpu().numpy()
    b = v0.cnn.head.bias.detach().cpu().numpy()
    Hv, Hvm = pooled(v0, Xv, device), pooled(v0, Xv_mix, device)
    grids = {"ctrl_prob_ema": LAMBDAS, "ctrl_prob_ma": WINDOWS, "ctrl_feat_ema": LAMBDAS}
    chosen = {"ctrl_v0": None}
    for variant, grid in grids.items():
        best = (-1.0, None)
        for p in grid:
            score = 0.5 * (np.mean(predict_variant(variant, p, Hv, W, b, sv) == yv)
                           + np.mean(predict_variant(variant, p, Hvm, W, b, sv) == yv))
            mark = ""
            if score > best[0]:
                best, mark = (score, p), " *best"
            print(f"      smoothing-strength search {variant:14s} param={p:<5} val_score={score:.4f}{mark}", flush=True)
        chosen[variant] = best[1]
    print(f"  [seed {seed}] chosen {chosen} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    summ = {v: {} for v in chosen}
    for i, (kind, sev) in enumerate(cfg.QUICK_CONDITIONS if args.quick else cfg.CONDITIONS):
        Xc = S.corrupt_stream_cond(Xte, run_te, kind, sev, seed, i)
        H = pooled(v0, Xc, device)
        for variant, param in chosen.items():
            pred = predict_variant(variant, param, H, W, b, ste)
            summ[variant][(kind, sev)] = float(np.mean(pred == yte))
            for sid, acc, f1 in metrics.subject_metrics(yte, pred, ste, K):
                rows.append({"seed": seed, "variant": variant, "corruption": kind,
                             "severity": str(sev), "subject": sid, "accuracy": acc, "macro_f1": f1})
    for v, d in summ.items():
        sev3 = {k[0]: x for k, x in d.items() if k[0] != "clean" and k[1] in (0.0, 1.5, (.03, 4.0), 0.30)}
        print(f"    {v:15s} clean={d[('clean', 0)]:.3f} severe: " + " ".join(f"{k}={x:.3f}" for k, x in sev3.items()), flush=True)
    return rows, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    ap.add_argument("--epochs", type=int, default=cfg.TRAIN["epochs"])
    ap.add_argument("--quick", action="store_true", help="smoke test: clean + severe level of each corruption")
    ap.add_argument("--out-dir", default=cfg.OUT_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in args.seeds:
        path = os.path.join(args.out_dir, f"ctrl_seed{seed}_subject.csv")
        if os.path.exists(path) and not args.force:
            print(f"seed {seed}: exists, skipping")
            continue
        rows, chosen = run_seed(seed, args, device)
        json.dump(chosen, open(os.path.join(args.out_dir, f"ctrl_seed{seed}_params.json"), "w"))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"seed {seed}: wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
