"""Run the preprocessing x model x corruption grid on the active dataset (UCI-HAR, MotionSense, WISDM or PAMAP2).

Test corruption is applied to the stitched continuous recordings (as in every other experiment), so
overlapping windows share the same corruption; --window-corruption restores the earlier per-window protocol.

For each seed and preprocessing step P, every model is trained on P(clean train)
and evaluated on P(corrupted test) for the clean set and 12 corruption conditions.
Outputs per seed (resumable): subject-level, class-level and SNR CSVs.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

from kalmanhar import config as cfg, data as D, metrics, models as M, preprocess as pp, stream as S

SUBJ_FIELDS = ["seed", "model", "prep", "corruption", "severity", "subject", "accuracy", "macro_f1"]
CLASS_FIELDS = ["seed", "model", "prep", "corruption", "severity", "class_id", "class_name", "accuracy"]
SNR_FIELDS = ["seed", "prep", "corruption", "severity", "signal_snr_db"]


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run_seed(seed, args, device):
    data, names, _ = D.load(seed)
    Xte, yte, ste = data["test"]
    conditions = cfg.QUICK_CONDITIONS if args.quick else cfg.CONDITIONS
    noisy = {}
    run_te = S.find_runs(Xte, ste)
    for i, (kind, sev) in enumerate(conditions):
        if args.window_corruption:                  # legacy protocol: each window corrupted independently
            noisy[(kind, sev)] = D.corrupt(Xte, kind, sev, seed, cond_index=i)
        else:                                       # each continuous recording corrupted once (shared by overlaps)
            noisy[(kind, sev)] = S.corrupt_stream_cond(Xte, run_te, kind, sev, seed, i)
    subj_rows, class_rows, snr_rows = [], [], []
    C, K = Xte.shape[-1], len(names)
    print(f"[grid seed {seed}] {len(args.preps)} preprocessing x {len(args.models)} models: train each model on P(clean train), "
          f"test on P(corrupted test) for {len(conditions)} conditions", flush=True)
    for prep in args.preps:
        t0 = time.time()
        print(f"  [grid seed {seed}] preprocessing = {prep}: preparing train/val/test sets ...", flush=True)
        Xtr_p = pp.apply(prep, data["train"][0])
        Xva_p = pp.apply(prep, data["val"][0])
        processed = {c: pp.apply(prep, x) for c, x in noisy.items()}
        for (kind, sev), xp in processed.items():
            snr_rows.append({"seed": seed, "prep": prep, "corruption": kind, "severity": str(sev),
                             "signal_snr_db": D.snr_db(Xte, xp)})
        d = {"train": (Xtr_p, data["train"][1]), "val": (Xva_p, data["val"][1])}
        for model_name in args.models:
            if model_name == "rf":
                model = M.fit_rf(Xtr_p, data["train"][1], seed)
            else:
                torch.manual_seed(seed)
                model, _ = M.fit_torch(M.build_torch(model_name, C, K), d, device, seed,
                                       epochs=args.epochs, tag=f"grid s{seed} {prep}/{model_name}")
            for (kind, sev), xp in processed.items():
                pred = M.predict_any(model, xp, device)
                base = {"seed": seed, "model": model_name, "prep": prep,
                        "corruption": kind, "severity": str(sev)}
                for sid, acc, f1 in metrics.subject_metrics(yte, pred, ste, K):
                    subj_rows.append({**base, "subject": sid, "accuracy": acc, "macro_f1": f1})
                for ci, cname in enumerate(names):
                    m = yte == ci
                    class_rows.append({**base, "class_id": ci, "class_name": cname,
                                       "accuracy": float(np.mean(pred[m] == yte[m]))})
            clean_acc = np.mean([r["accuracy"] for r in subj_rows[-len(np.unique(ste)) * len(processed):]
                                 if r["corruption"] == "clean" and r["model"] == model_name] or [np.nan])
            print(f"  seed={seed} prep={prep:16s} model={model_name:9s} clean subj-acc={clean_acc:.4f}", flush=True)
        print(f"[seed {seed}] prep={prep} done in {time.time()-t0:.0f}s", flush=True)
    return subj_rows, class_rows, snr_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    ap.add_argument("--preps", nargs="+", default=cfg.PREPS)
    ap.add_argument("--models", nargs="+", default=cfg.MODELS)
    ap.add_argument("--epochs", type=int, default=cfg.TRAIN["epochs"])
    ap.add_argument("--quick", action="store_true", help="smoke test: clean + severe level of each corruption")
    ap.add_argument("--out-dir", default=cfg.OUT_DIR)
    ap.add_argument("--force", action="store_true", help="recompute seeds that already have results")
    ap.add_argument("--window-corruption", action="store_true",
                    help="legacy protocol: corrupt each window independently (default: corrupt continuous recordings)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"tuned params from: {cfg.load_tuned(args.out_dir)}", flush=True)
    print(f"device={device} params={cfg.PREP_PARAMS}", flush=True)
    for seed in args.seeds:
        path = os.path.join(args.out_dir, f"grid_seed{seed}_subject.csv")
        if os.path.exists(path) and not args.force:
            print(f"seed {seed}: results exist, skipping (use --force)")
            continue
        subj, cls, snr = run_seed(seed, args, device)
        write_csv(os.path.join(args.out_dir, f"grid_seed{seed}_class.csv"), CLASS_FIELDS, cls)
        write_csv(os.path.join(args.out_dir, f"grid_seed{seed}_snr.csv"), SNR_FIELDS, snr)
        write_csv(path, SUBJ_FIELDS, subj)          # written last: marks the seed complete
        print(f"seed {seed}: wrote {len(subj)} subject rows", flush=True)


if __name__ == "__main__":
    main()
