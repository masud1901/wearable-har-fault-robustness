"""Choose preprocessing hyper-parameters on VALIDATION subjects only.

For each candidate, a matched 1D-CNN is trained on P(clean train) and scored on
the validation subjects: mean of clean accuracy and accuracy on a mixed
mid-severity corruption set. Test subjects are never touched.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

from kalmanhar import config as cfg, data as D, models as M, preprocess as pp

GRIDS = {
    "butterworth": {"cutoff": [0.12, 0.2, 0.32, 0.48, 0.64]},   # fractions of Nyquist; converted to Hz below
    "kalman_fixed": {"q": [0.2, 0.5, 2.0], "r": [0.1, 0.5, 2.0]},
    "kalman_adaptive": {"q": [0.2, 0.5, 2.0], "alpha": [0.25, 0.5, 1.0]},
    "wavelet": {"level": [1, 2], "thr_scale": [0.5, 1.0, 1.5]},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=min(10, cfg.TRAIN["epochs"]))
    ap.add_argument("--only", nargs="*", default=list(GRIDS))
    ap.add_argument("--out-dir", default=cfg.OUT_DIR)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, names, _ = D.load(args.seed)
    Xtr, ytr, _ = data["train"]
    Xv, yv, sv = data["val"]
    Xv_noisy = D.corrupt_val(Xv, args.seed)
    out_path = os.path.join(args.out_dir, "tuned_params.json")
    os.makedirs(args.out_dir, exist_ok=True)
    state = json.load(open(out_path)) if os.path.exists(out_path) else {"best": {}, "trials": []}
    for name in args.only:
        keys = list(GRIDS[name])
        grid = dict(GRIDS[name])
        if name == "butterworth":                                   # same Hz grid as before at 50 Hz (3..16 Hz)
            grid["cutoff"] = [round(f * cfg.FS / 2.0, 2) for f in grid["cutoff"]]
        for values in itertools.product(*grid.values()):
            params = dict(zip(keys, values))
            t = time.time()
            d = {"train": (pp.apply(name, Xtr, params), ytr), "val": (pp.apply(name, Xv, params), yv)}
            torch.manual_seed(args.seed)
            model, _ = M.fit_torch(M.build_torch("cnn", Xtr.shape[-1], len(names)), d, device,
                                   args.seed, epochs=args.epochs, tag=f"tune {name}", log_every=10)
            clean = float(np.mean(M.predict(model, d["val"][0], device) == yv))
            noisy = float(np.mean(M.predict(model, pp.apply(name, Xv_noisy, params), device) == yv))
            score = (clean + noisy) / 2
            state["trials"].append({"prep": name, "params": params, "val_clean": clean,
                                    "val_mixed_corrupt": noisy, "score": score})
            print(f"{name:16s} {params} clean={clean:.4f} mixed={noisy:.4f} score={score:.4f} "
                  f"({time.time()-t:.0f}s)", flush=True)
        trials = [x for x in state["trials"] if x["prep"] == name]
        best = max(trials, key=lambda x: x["score"])
        state["best"][name] = best["params"]
        print(f"==> {name} best: {best['params']} score={best['score']:.4f}", flush=True)
        json.dump(state, open(out_path, "w"), indent=2)


if __name__ == "__main__":
    main()
