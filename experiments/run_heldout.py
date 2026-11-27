"""Held-out corruption: does robustness transfer to a corruption type the model never saw?

Augmented models in run_noiseaware.py are trained on the same four corruption types they are tested on.
Here every learned remedy is trained on three types and tested on the fourth (leave one corruption out);
the held-out type is also excluded from the validation data used to pick the best epoch.

Models per seed (all the same small CNN classifier):
  clean              trained on clean data
  clean_sigkf        trained and tested on adaptive-Kalman-filtered input
  clean_chain        trained and tested on the classical DSP chain (interpolate -> Hampel -> band-pass)
  dae_all / dae_wo_<k>      learned denoiser (all types / all but <k>) in front of the clean classifier
  aug_all / aug_wo_<k>      corruption augmentation (all types / all but <k>)
  aug_all_chain / aug_wo_<k>_chain   augmentation on DSP-chain-filtered input

Outputs per seed: ho_seed<s>_subject.csv (accuracy per subject) and ho_seed<s>_inv.csv (embedding
invariance: cosine similarity and relative distance between the clean and the corrupted embedding of
each test window, averaged over windows).
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from kalmanhar import config as cfg, data as D, denoise as DN, kalman_layers as kf, metrics, preprocess as pp, stream as S

FIELDS = ["seed", "variant", "corruption", "severity", "subject", "accuracy", "macro_f1"]
INV_FIELDS = ["seed", "variant", "corruption", "severity", "cos_sim", "rel_dist"]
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


@torch.no_grad()
def embed(model, X, device, batch=2048):
    out = []
    for s0 in range(0, len(X), batch):
        z = model.cnn.trunk(torch.from_numpy(X[s0:s0 + batch].transpose(0, 2, 1).copy()).to(device))
        out.append(model.cnn.pool(z).squeeze(-1).cpu().numpy())
    return np.concatenate(out)


def invariance(E0, E):
    cos = np.sum(E0 * E, 1) / (np.linalg.norm(E0, axis=1) * np.linalg.norm(E, axis=1) + 1e-8)
    rel = np.linalg.norm(E - E0, axis=1) / (np.linalg.norm(E0, axis=1) + 1e-8)
    return float(cos.mean()), float(rel.mean())


FRONTENDS = {"rts": lambda X: pp.apply("kalman_rts", X),
             "base": lambda X: pp.apply("baseline", X),
             "both": lambda X: pp.apply("kalman_rts", pp.apply("baseline", X))}


def combo_specs(seed, args, data, run_tr, run_v, fit):
    """--combo: augmentation (all types / all but <k>) with a matched filter front end, plus references
    trained in the same run: clean, clean_<f>, aug_<sfx> (no filter), aug_<sfx>_<f>."""
    Xtr, Xv = data["train"][0], data["val"][0]
    specs, t0 = {}, time.time()
    m, _ = fit("clean")
    specs["clean"] = (m, None, None)
    for f, fn in FRONTENDS.items():
        m, _ = fit(f"clean+{f}", transform=fn)
        specs[f"clean_{f}"] = (m, f, fn)
    for held in (None,) + KINDS:
        kinds = tuple(k for k in KINDS if k != held)
        sfx = "all" if held is None else f"wo_{held}"
        aug, vmix = make_augment(Xtr, run_tr, kinds), mixed_validation(Xv, run_v, seed, kinds)
        m, _ = fit(f"aug_{sfx}", augment=aug, val_extra=vmix)
        specs[f"aug_{sfx}"] = (m, None, None)
        for f, fn in FRONTENDS.items():
            m, _ = fit(f"aug_{sfx}_{f}", augment=aug, val_extra=vmix, transform=fn)
            specs[f"aug_{sfx}_{f}"] = (m, f, fn)
        print(f"  [seed {seed}] combo {sfx} done ({time.time()-t0:.0f}s)", flush=True)
    return specs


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
    filters = {"sigkf": lambda X: pp.apply("kalman_adaptive", X), "chain": lambda X: pp.apply("dsp_chain", X)}
    specs, t0 = {}, time.time()                    # name -> (classifier, transform key, transform fn)
    fit = lambda tag, **kw: kf.fit_kf(kf.KFCNN(C, K, "none"), data, device, seed, epochs=args.epochs, tag=tag, **kw)

    if args.combo:
        specs = combo_specs(seed, args, data, run_tr, run_v, fit)
        return evaluate(specs, corrupted, yte, ste, K, seed, device)

    clean, _ = fit("clean")
    specs["clean"] = (clean, None, None)
    for key, fn in filters.items():
        m, _ = fit(f"clean+{key}", transform=fn)
        specs[f"clean_{key}"] = (m, key, fn)
    print(f"  [seed {seed}] clean models done ({time.time()-t0:.0f}s)", flush=True)

    for held in (None,) + KINDS:
        kinds = tuple(k for k in KINDS if k != held)
        sfx = "all" if held is None else f"wo_{held}"
        aug, vmix = make_augment(Xtr, run_tr, kinds), mixed_validation(Xv, run_v, seed, kinds)
        dae, mse = DN.fit_denoiser(Xtr, aug, Xv, make_augment(Xv, run_v, kinds), device, seed,
                                   epochs=args.epochs, tag=f"dae_{sfx}")
        specs[f"dae_{sfx}"] = (clean, f"dae_{sfx}", lambda X, d=dae: DN.apply(d, X, device))
        m, val = fit(f"aug_{sfx}", augment=aug, val_extra=vmix)
        specs[f"aug_{sfx}"] = (m, None, None)
        m, val_c = fit(f"aug_{sfx}_chain", augment=aug, val_extra=vmix, transform=filters["chain"])
        specs[f"aug_{sfx}_chain"] = (m, "chain", filters["chain"])
        print(f"  [seed {seed}] {sfx}: dae mse={mse:.4f} aug val={val:.4f} aug+chain val={val_c:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    return evaluate(specs, corrupted, yte, ste, K, seed, device)


def evaluate(specs, corrupted, yte, ste, K, seed, device):
    """specs: name -> (classifier, transform key, transform fn). Accuracy per subject and embedding invariance."""
    rows, inv_rows, E0, severe = [], [], {}, {v: {} for v in specs}
    for (kind, sev), Xc in corrupted.items():        # clean first; transformed sets live for one condition only
        transformed = {}
        for variant, (m, key, fn) in specs.items():
            if key is None:
                Xin = Xc
            else:
                if key not in transformed:
                    transformed[key] = fn(Xc)
                Xin = transformed[key]
            pred = kf.predict(m, Xin, ste, device)
            if kind == "clean" or sev == cfg.SEVERITIES[kind][-1]:
                severe[variant][kind] = float(np.mean(pred == yte))
            for sid, acc, f1 in metrics.subject_metrics(yte, pred, ste, K):
                rows.append({"seed": seed, "variant": variant, "corruption": kind,
                             "severity": str(sev), "subject": sid, "accuracy": acc, "macro_f1": f1})
            E = embed(m, Xin, device)
            if kind == "clean":
                E0[variant] = E
            cos, rel = invariance(E0[variant], E)
            inv_rows.append({"seed": seed, "variant": variant, "corruption": kind, "severity": str(sev),
                             "cos_sim": cos, "rel_dist": rel})
    for variant, sv_ in severe.items():
        print(f"    {variant:20s} " + " ".join(f"{k}={x:.3f}" for k, x in sv_.items()), flush=True)
    return rows, inv_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    ap.add_argument("--epochs", type=int, default=cfg.TRAIN["epochs"])
    ap.add_argument("--quick", action="store_true", help="smoke test: clean + severe level of each corruption")
    ap.add_argument("--out-dir", default=cfg.OUT_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--combo", action="store_true",
                    help="augmentation with a matched filter front end (RTS, median baseline, both); writes hc_seed*")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    print("tuned parameters:", load_tuned_strict(args.out_dir), flush=True)
    for seed in args.seeds:
        prefix = "hc" if args.combo else "ho"
        path = os.path.join(args.out_dir, f"{prefix}_seed{seed}_subject.csv")
        if os.path.exists(path) and not args.force:
            print(f"seed {seed}: exists, skipping")
            continue
        rows, inv_rows = run_seed(seed, args, device)
        with open(os.path.join(args.out_dir, f"{prefix}_seed{seed}_inv.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=INV_FIELDS)
            w.writeheader()
            w.writerows(inv_rows)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"seed {seed}: wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
