"""MLROD real-fault study (docs/predictions_raman.md, frozen; notes in docs/predictions_raman_notes.md).

Pipeline for every model: raw counts -> min-max per spectrum -> [training only: augmentation] -> filter ->
min-max -> 1D CNN. Test data (clean and dusty slabs) are never modified except by the model's own filter.

Variants (all trained per seed):
  none                          undefended
  despike, savgol, als, chain   filters of the field (chain = despike -> Savitzky-Golay -> ALS)
  kf_fixed, kf_adaptive, kf_rts our Kalman models
  aug_full                      augmentation: noise, background, spikes, contrast
  aug_wobg                      augmentation without the background family
  aug_wobg_als                  aug_wobg behind ALS (prediction R11)

Filter parameters are tuned once (seed 0) on the clean validation blocks with short training runs.
Epochs are selected on clean validation accuracy for every variant.

Outputs (--out-dir): tuned.json, severity.npz (indices of every test spectrum, computed once),
pred_seed<s>.npz (per variant: predictions and class-prototype cosine similarity on clean, dusty and
excluded 'Unknown' dusty spectra; validation accuracy).
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

from kalmanhar import preprocess as pp, raman as R

VARIANTS = ["none", "despike", "savgol", "als", "chain", "kf_fixed", "kf_adaptive", "kf_rts",
            "aug_full", "aug_wobg", "aug_wobg_als"]
FILTER_OF = {"none": None, "despike": "despike", "savgol": "savgol", "als": "als", "chain": "chain",
             "kf_fixed": "kf_fixed", "kf_adaptive": "kf_adaptive", "kf_rts": "kf_rts",
             "aug_full": None, "aug_wobg": None, "aug_wobg_als": "als"}
AUG_OF = {"aug_full": ("noise", "background", "spikes", "contrast"),
          "aug_wobg": ("noise", "spikes", "contrast"), "aug_wobg_als": ("noise", "spikes", "contrast")}
GRIDS = {"despike": [{"k": 6.0}, {"k": 10.0}, {"k": 14.0}],
         "savgol": [{"window": 7, "order": 3}, {"window": 11, "order": 3}, {"window": 21, "order": 3}],
         "als": [{"lam": 1e4, "p": 0.01}, {"lam": 1e5, "p": 0.01}, {"lam": 1e6, "p": 0.01}],
         "kf_fixed": [{"q": 1e-4, "r": 1e-2}, {"q": 1e-3, "r": 1e-2}, {"q": 1e-2, "r": 1e-2}],
         "kf_adaptive": [{"q": 1e-4, "alpha": 1.0}, {"q": 1e-3, "alpha": 1.0}, {"q": 1e-2, "alpha": 1.0}],
         "kf_rts": [{"q": 1e-4, "alpha": 1.0}, {"q": 1e-3, "alpha": 1.0}, {"q": 1e-2, "alpha": 1.0}]}
N_AUG_COPIES = 4


# ---------------------------------------------------------------- filters (on min-max scaled spectra)
def _kf(fn, X, **p):
    # shift away from 0: the Kalman code treats exact zeros as missing samples
    return (fn((X + 1.0)[..., None].astype(np.float32), **p)[..., 0] - 1.0).astype(np.float32)


def _apply_one(name, X, p):
    if name == "despike":
        return R.despike(X, **p)
    if name == "savgol":
        return R.savgol(X, **p)
    if name == "als":
        return R.als(X, **p)
    if name == "chain":
        return R.standard_chain(X, k=p["despike"]["k"], window=p["savgol"]["window"],
                                order=p["savgol"]["order"], lam=p["als"]["lam"], p=p["als"]["p"])
    if name == "kf_fixed":
        return _kf(pp.kalman_fixed, X, **p)
    if name == "kf_adaptive":
        return _kf(pp.kalman_adaptive, X, **p)
    if name == "kf_rts":
        return _kf(pp.kalman_rts, X, **p)
    raise ValueError(name)


def apply_filter(name, X, p, workers):
    """Filter in parallel chunks, then min-max again."""
    if name is None:
        return R.minmax(X)
    chunks = np.array_split(X, max(1, workers * 4))
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_apply_one, [name] * len(chunks), chunks, [p] * len(chunks)))
    return R.minmax(np.concatenate(out))


# ---------------------------------------------------------------- augmentation (training only)
def augment(X, families, rng):
    """One augmented copy of min-max scaled spectra; each family is applied with probability 0.5."""
    N, L = X.shape
    out = X.copy()
    t = np.linspace(0.0, 1.0, L, dtype=np.float32)
    use = {f: rng.random(N) < 0.5 for f in families}
    if "background" in families:                       # smooth positive background: cubic plus broad bump
        c = rng.normal(0, 1, (N, 4)).astype(np.float32)
        poly = c[:, :1] + c[:, 1:2] * t + c[:, 2:3] * t ** 2 + c[:, 3:4] * t ** 3
        mu, sd = rng.uniform(0, 1, (N, 1)), rng.uniform(0.15, 0.6, (N, 1))
        bump = np.exp(-0.5 * ((t - mu) / sd) ** 2)
        bg = poly - poly.min(1, keepdims=True) + rng.uniform(0, 1, (N, 1)) * bump
        bg = bg / (bg.max(1, keepdims=True) + 1e-9) * rng.uniform(0.2, 2.0, (N, 1))
        out[use["background"]] += bg[use["background"]].astype(np.float32)
    if "contrast" in families:                         # change of relative peak heights
        g = rng.uniform(0.6, 1.6, (N, 1)).astype(np.float32)
        sel = use["contrast"]
        out[sel] = np.clip(out[sel], 0, None) ** g[sel]
    if "spikes" in families:                           # 1-2 pixel cosmic-ray-like events
        for i in np.flatnonzero(use["spikes"]):
            for _ in range(rng.poisson(3) + 1):
                j = int(rng.integers(0, L - 1))
                w = 1 + int(rng.random() < 0.3)
                out[i, j:j + w] += rng.uniform(0.3, 3.0)
    if "noise" in families:
        sel = use["noise"]
        out[sel] += rng.normal(0, 1, (sel.sum(), L)).astype(np.float32) * rng.uniform(0.005, 0.08, (sel.sum(), 1)).astype(np.float32)
    return R.minmax(out)


# ---------------------------------------------------------------- model
class SpecCNN(nn.Module):
    def __init__(self, n_classes, width=32):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv1d(cin, cout, 7, padding=3), nn.BatchNorm1d(cout), nn.ReLU(),
                                 nn.MaxPool1d(2))
        self.trunk = nn.Sequential(block(1, 16), block(16, width), block(width, 2 * width), block(2 * width, 2 * width))
        self.head = nn.Linear(2 * width, n_classes)

    def embed(self, x):                                # (B, L) -> (B, D)
        return self.trunk(x[:, None, :]).mean(-1)

    def forward(self, x):
        return self.head(self.embed(x))


class Published(nn.Module):
    """Wraps a published Raman classifier: (B, L) in, logits out. RamanNet also returns an embedding."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def outputs(self, x):
        out = self.net(x[:, None, :])
        return out if isinstance(out, tuple) else (out, None)

    def forward(self, x):
        return self.outputs(x)[0]


def _published(name, n_classes):
    from kalmanhar import raman_models as M
    return Published({"deepcnn": lambda: M.DeepCNN(num_classes=n_classes),
                      "sanet": lambda: M.ScaleAdaptiveNet(num_classes=n_classes),
                      "ramannet": lambda: M.RamanNet(num_classes=n_classes),
                      "vit": lambda: M.ViT(patch_size=128, p=0.1, num_classes=n_classes),
                      "ramanformer": lambda: M.RamanFormer(num_classes=n_classes),
                      "resnet": lambda: M.ResNet([100] * 6, [2] * 6, input_dim=1024, in_channels=64,
                                                 n_classes=n_classes)}[name]())


# Training recipes: ours as before; the published models as in their sources (Sineesh & Kamsali's MLROD
# scripts: Adam, 40 epochs, early stopping after 10 epochs without improvement; Ho et al.: Adam with
# betas (0.5, 0.999), patience 5, 30 epochs). Batch 128 except RamanFormer (32, as in its script).
MODELS = {
    "spec_cnn": dict(lr=1e-3, batch=256, epochs=None, patience=None, amp=False),
    "deepcnn": dict(lr=1e-3, batch=128, epochs=40, patience=10, amp=True),
    "sanet": dict(lr=1e-3, batch=128, epochs=40, patience=10, amp=True),
    "ramannet": dict(lr=1e-3, batch=128, epochs=40, patience=10, amp=True, triplet=True),
    "vit": dict(lr=1e-5, batch=128, epochs=40, patience=10, amp=True),
    "ramanformer": dict(lr=1e-4, batch=32, epochs=40, patience=10, amp=True),
    "resnet": dict(lr=1e-3, batch=128, epochs=30, patience=5, amp=True, betas=(0.5, 0.999)),
}


def train(pools, y, Xv, yv, n_classes, device, seed, epochs, batch=256, lr=1e-3, tag="", arch="spec_cnn",
          patience=None, amp=False, triplet=False, betas=(0.9, 0.999)):
    """pools: list of training arrays (same order of spectra); one pool is drawn per epoch.
    The epoch with the best clean validation accuracy is kept; optional early stopping (patience)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 11)
    model = (SpecCNN(n_classes) if arch == "spec_cnn" else _published(arch, n_classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=betas)
    use_amp = amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    tl = None
    if triplet:
        from kalmanhar.raman_models import TripletLoss
        tl = TripletLoss(device)
    best_ep = 0
    yt = torch.from_numpy(y.astype(np.int64)).to(device)
    Xvt = torch.from_numpy(Xv).to(device)
    best, best_state = -1.0, None
    for ep in range(epochs):
        Xt = torch.from_numpy(pools[ep % len(pools)]).to(device)
        model.train()
        order = torch.from_numpy(rng.permutation(len(y))).to(device)
        for b in range(0, len(y), batch):
            idx = order[b:b + batch]
            if len(idx) < 2:                               # BatchNorm needs more than one sample
                continue
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if tl is not None:                         # RamanNet: 0.5 cross-entropy + 0.5 triplet, as published
                    logits, emb = model.outputs(Xt[idx])
                    loss = 0.5 * nn.functional.cross_entropy(logits, yt[idx]) + 0.5 * tl(emb.float(), yt[idx])
                else:
                    loss = nn.functional.cross_entropy(model(Xt[idx]), yt[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        acc = float((predict(model, Xvt)[0] == yv).mean())
        if acc > best:
            best, best_ep, best_state = acc, ep, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"    {tag:22s} epoch {ep + 1:2d}/{epochs} val_acc={acc:.4f} best={best:.4f}", flush=True)
        del Xt
        if patience is not None and ep - best_ep >= patience:
            print(f"    {tag:22s} early stop at epoch {ep + 1} (best {best_ep + 1})", flush=True)
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


@torch.no_grad()
def predict(model, X, batch=4096):
    model.eval()
    preds, embs = [], []
    batch = batch if isinstance(model, SpecCNN) else 512
    for b in range(0, len(X), batch):
        xb = X[b:b + batch] if torch.is_tensor(X) else torch.from_numpy(X[b:b + batch]).to(next(model.parameters()).device)
        if isinstance(model, SpecCNN):
            e = model.embed(xb)
            logits = model.head(e)
        else:                                              # published models: logits stand in for the embedding
            logits = model(xb).float()
            e = logits
        preds.append(logits.argmax(1).cpu().numpy())
        embs.append(e.cpu().numpy())
    return np.concatenate(preds), np.concatenate(embs)


def prototype_similarity(E, y, protos):
    """Cosine similarity between each embedding and the training prototype of its true class."""
    P = protos[y]
    return np.sum(E * P, 1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(P, axis=1) + 1e-9)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/mlrod_cache.npz")
    ap.add_argument("--out-dir", default="results_raman")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--tune-epochs", type=int, default=6)
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--models", nargs="+", default=["spec_cnn"], choices=list(MODELS))
    ap.add_argument("--no-severity", action="store_true", help="skip the severity indices (not needed for R10)")
    ap.add_argument("--quick", action="store_true", help="smoke test: subsample, 2 epochs")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    base = R.load(a.cache, seed=0, keep_unknown=True)
    Xc, yc, _ = base["test_clean"]
    Xd, yd, info_d = base["test_dusty"]
    Xu = base["test_dusty_unknown"][0]
    if a.quick:
        Xc, yc, Xd, yd, Xu = Xc[::50], yc[::50], Xd[::50], yd[::50], Xu[::50]
    n_classes = int(base["classes"].max()) + 1
    np.savez(os.path.join(a.out_dir, "labels.npz"), clean_y=yc, dusty_y=yd)

    sev_path = os.path.join(a.out_dir, "severity.npz")
    if not os.path.exists(sev_path) and not a.no_severity:
        print("severity indices of the test spectra (frozen definitions) ...", flush=True)
        sev = {}
        for name, X in (("clean", Xc), ("dusty", Xd)):
            chunks = np.array_split(X, max(1, a.workers * 4))
            with ProcessPoolExecutor(a.workers) as ex:
                parts = list(ex.map(R.severity, chunks))
            for k in ("background", "snr", "cosmic"):
                sev[f"{name}_{k}"] = np.concatenate([p[k] for p in parts])
        np.savez(sev_path, **sev, clean_y=yc, dusty_y=yd, dusty_slab=info_d["slab"],
                 clean_slab=base["test_clean"][2]["slab"], excluded=json.dumps(base["excluded"]))
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)

    # ---- tuning (seed 0, clean validation only)
    tuned_path = os.path.join(a.out_dir, "tuned.json")
    frozen_tuning = os.path.join(R.__file__.rsplit("kalmanhar", 1)[0], "configs", "tuned", "mlrod.json")
    tuned = (json.load(open(tuned_path)) if os.path.exists(tuned_path)
             else json.load(open(frozen_tuning)) if os.path.exists(frozen_tuning) else {})
    d0 = R.load(a.cache, seed=0)
    Xtr0, ytr0, _ = d0["train"]
    Xv0, yv0, _ = d0["val"]
    if a.quick:
        Xtr0, ytr0, Xv0, yv0 = Xtr0[::40], ytr0[::40], Xv0[::20], yv0[::20]
    Xtr0, Xv0 = R.minmax(Xtr0), R.minmax(Xv0)
    used = {FILTER_OF[v] for v in a.variants if FILTER_OF[v]}
    if "chain" in used:
        used |= {"despike", "savgol", "als"}
    for name, grid in GRIDS.items():
        if name in tuned or name not in used:
            continue
        scores = []
        for p in grid:
            m, acc = train([apply_filter(name, Xtr0, p, a.workers)], ytr0, apply_filter(name, Xv0, p, a.workers), yv0,
                           n_classes, device, 0, 2 if a.quick else a.tune_epochs, tag=f"tune {name}")
            scores.append(acc)
            print(f"  tune {name} {p}: val_acc={acc:.4f}", flush=True)
        tuned[name] = grid[int(np.argmax(scores))]
        json.dump(tuned, open(tuned_path, "w"), indent=2)
    print("tuned:", tuned, flush=True)
    params = dict(tuned)
    if all(k in tuned for k in ("despike", "savgol", "als")):
        params["chain"] = {"despike": tuned["despike"], "savgol": tuned["savgol"], "als": tuned["als"]}

    # ---- per seed: training sets are built once per variant and shared by every model
    def out_path(model, seed):
        return os.path.join(a.out_dir, f"pred_seed{seed}.npz" if model == "spec_cnn" else f"pred_{model}_seed{seed}.npz")

    for seed in a.seeds:
        todo = [m for m in a.models if not os.path.exists(out_path(m, seed))]
        if not todo:
            print(f"seed {seed}: all models exist, skipping")
            continue
        d = R.load(a.cache, seed=seed)
        Xtr, ytr, _ = d["train"]
        Xv, yv, _ = d["val"]
        if a.quick:
            Xtr, ytr, Xv, yv = Xtr[::40], ytr[::40], Xv[::20], yv[::20]
        Xtr, Xv = R.minmax(Xtr), R.minmax(Xv)
        rng = np.random.default_rng([9000, seed])
        aug_pools = {}
        results = {m: {} for m in todo}
        for v in a.variants:
            f, fam = FILTER_OF[v], AUG_OF.get(v)
            p = params.get(f, {}) if f else {}
            if fam:
                if fam not in aug_pools:
                    aug_pools[fam] = [augment(Xtr, fam, rng) for _ in range(N_AUG_COPIES)]
                pools = [apply_filter(f, P, p, a.workers) for P in [Xtr] + aug_pools[fam]]
            else:
                pools = [apply_filter(f, Xtr, p, a.workers)]
            Xv_f = apply_filter(f, Xv, p, a.workers)
            tests = {split: apply_filter(f, R.minmax(X), p, a.workers) for split, X in (("clean", Xc), ("dusty", Xd), ("unknown", Xu))}
            for m in todo:
                cfg_m = MODELS[m]
                epochs = 2 if a.quick else (cfg_m["epochs"] or a.epochs)
                model, vacc = train(pools, ytr, Xv_f, yv, n_classes, device, seed, epochs, batch=cfg_m["batch"],
                                    lr=cfg_m["lr"], tag=f"s{seed} {m} {v}", arch=m, patience=cfg_m["patience"],
                                    amp=cfg_m["amp"], triplet=cfg_m.get("triplet", False),
                                    betas=cfg_m.get("betas", (0.9, 0.999)))
                _, Etr = predict(model, pools[0])
                protos = np.stack([Etr[ytr == c].mean(0) if (ytr == c).any() else np.zeros(Etr.shape[1])
                                   for c in range(n_classes)])
                res = results[m]
                for split, y in (("clean", yc), ("dusty", yd)):
                    pr, E = predict(model, tests[split])
                    res[f"{v}__{split}_pred"] = pr.astype(np.int16)
                    res[f"{v}__{split}_sim"] = prototype_similarity(E, y, protos).astype(np.float32)
                res[f"{v}__unknown_pred"] = predict(model, tests["unknown"])[0].astype(np.int16)
                res[f"{v}__val_acc"] = np.float32(vacc)
                print(f"  seed {seed} {m:11s} {v:14s} val={vacc:.4f} clean={(res[f'{v}__clean_pred'] == yc).mean():.4f} "
                      f"dusty={(res[f'{v}__dusty_pred'] == yd).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
            del pools, tests
        for m in todo:
            np.savez_compressed(out_path(m, seed), **results[m])
            print(f"seed {seed}: wrote {out_path(m, seed)}", flush=True)


if __name__ == "__main__":
    main()
