"""Why do predictions collapse onto a particular activity? (exploratory; inference only, no training)

Uses the checkpoints of experiments/run_breakdown.py (deep models, clean training). For every model and seed, at the
most extreme level of each fault:
  fault      the corrupted test windows (as in the stress test)
  rescaled   the same, with each window and channel given back the mean and spread of its clean copy (diagnostic:
             needs the clean window). If the favoured class goes away, the change of level or amplitude caused it.
  stats only pure noise given each clean window's mean and spread: no activity pattern. This is the CONTROL for
             "rescaled": whatever accuracy it reaches comes from those two statistics alone
  fault only the fault applied to an all-zero recording: no activity in the input at all
and on clean windows multiplied by a constant (amplitude only).

    python3 -m analysis.why_class --ckpt-dir <dir with <dataset>/ckpt_*.pt> --results-dir <stress results>
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from experiments.run_breakdown import conditions
from kalmanhar import config as cfg, data as D, kalman_layers as kf, stream as S

MODELS = ("resnet", "inception", "deepconvlstm")
SCALES = (0.1, 0.5, 2.0, 4.0)


def rescale(Xc, X):
    """Give every (window, channel) of Xc the mean and standard deviation of the clean window."""
    m, s = Xc.mean(1, keepdims=True), Xc.std(1, keepdims=True)
    return ((Xc - m) / (s + 1e-8) * X.std(1, keepdims=True) + X.mean(1, keepdims=True)).astype(np.float32)


def main(ckpt_dir, results_dir, datasets, out):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    conds = conditions(1)
    worst = {kind: next((i, v) for i, (k, lvl, v) in enumerate(conds) if k == kind and lvl == 9)
             for kind in ("awgn", "drift", "spikes", "dropout")}
    rows, shares = [], []                                     # top class per run; share of every class per run
    for ds in datasets:
        cfg.DATASET = ds
        for seed in (0, 1, 2):
            data, names, _ = D.load(seed)
            X, y, subj = data["test"]
            run = S.find_runs(X, subj)
            inputs = {("clean", "fault"): X}
            for kind, (ci, sev) in worst.items():
                Xc = S.corrupt_stream(X, run, kind, sev, np.random.default_rng([31000, ci]))
                inputs[(kind, "fault")] = Xc
                inputs[(kind, "rescaled")] = rescale(Xc, X)
                if kind != "dropout":                         # removing samples from zeros leaves zeros
                    inputs[(kind, "fault only")] = S.corrupt_stream(np.zeros_like(X), run, kind, sev,
                                                                    np.random.default_rng([31000, ci]))
            noise = np.random.default_rng([32000, seed]).normal(size=X.shape).astype(np.float32)
            inputs[("clean", "stats only")] = rescale(noise, X)
            for f in SCALES:
                inputs[("clean", f"x{f}")] = (X * f).astype(np.float32)
            for name in MODELS:
                path = os.path.join(ckpt_dir, ds, f"ckpt_seed{seed}_{name}_clean.pt")
                if not os.path.exists(path):
                    continue
                ck = torch.load(path, map_location=device)
                model = kf.KFCNN(ck["channels"], len(ck["classes"]), "none", backbone=ck["backbone"]).to(device)
                model.load_state_dict(ck["state_dict"])
                saved = np.load(os.path.join(results_dir, ds, f"preds_seed{seed}_{name}.npz"))
                for (kind, variant), Xin in inputs.items():
                    pred = kf.predict_windows(model, Xin, device)
                    if variant == "fault":                    # must reproduce the stress test's predictions
                        ci = 0 if kind == "clean" else worst[kind][0]
                        agree = float(np.mean(saved[f"{name}__clean"][ci] == pred))
                        assert agree > 0.99, (ds, seed, name, kind, agree)
                    share = np.bincount(pred, minlength=len(names)) / len(pred)
                    k = int(share.argmax())
                    shares += [dict(dataset=ds, model=name, seed=seed, fault=kind, variant=variant, cls=c,
                                    share=share[i]) for i, c in enumerate(names)]
                    acc = float("nan") if variant == "fault only" else float(np.mean(pred == y))
                    rows.append(dict(dataset=ds, model=name, seed=seed, fault=kind, variant=variant,
                                     top_class=names[k], top_share=share[k], accuracy=acc))
    df = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    df.round(4).to_csv(os.path.join(out, "why_class.csv"), index=False)
    pd.DataFrame(shares).round(4).to_csv(os.path.join(out, "why_class_shares.csv"), index=False)

    def cell(g):
        top = g.top_class.mode().iloc[0]
        n = int((g.top_class == top).sum())
        return f"{top} {n}/{len(g)} share {g.top_share.mean():.0%}" + \
               ("" if g.accuracy.isna().all() else f" acc {g.accuracy.mean():.0%}")

    print("favoured class: how many (model, seed) runs agree, mean share of the top class, mean accuracy")
    for key, g in df.groupby(["dataset", "fault", "variant"], sort=False):
        print(f"{key[0]:12s} {key[1]:8s} {key[2]:11s} {cell(g)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="results_kaggle/chain/stress/checkpoints")
    ap.add_argument("--results-dir", default="results_kaggle/chain/stress/results_stress")
    ap.add_argument("--datasets", nargs="+", default=["wisdm", "uci_har", "motionsense"])
    ap.add_argument("--out", default="results_kaggle/chain/stress/why_class")
    a = ap.parse_args()
    main(a.ckpt_dir, a.results_dir, a.datasets, a.out)
