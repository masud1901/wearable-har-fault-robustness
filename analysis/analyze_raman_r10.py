"""R10 of docs/predictions_raman.md (frozen): do R1-R3 hold for the published Raman models?

Counting rule (note N3, recorded before the run): R1, R2 and R3 are evaluated per model with the frozen
thresholds; R10 is supported if each of R1, R2 and R3 holds for at least 4 of the 5 published models
(DeepCNN, SANet, RamanNet, ViT, RamanFormer). ResNet (Ho et al. 2019) and our CNN are reported alongside
but are not counted. Both Delta and Delta_m (note N1) are reported.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from kalmanhar.metrics import bootstrap_test

PUBLISHED = ["deepcnn", "sanet", "ramannet", "vit", "ramanformer"]
EXTRA = ["resnet", "spec_cnn"]


def main(results):
    lab = np.load(os.path.join(results, "labels.npz"))
    yc, yd = lab["clean_y"], lab["dusty_y"]
    nc, nd = np.bincount(yc, minlength=15), np.bincount(yd, minlength=15)
    shared = [c for c in range(15) if nc[c] >= 50 and nd[c] >= 50]
    w = nc[shared] / nc[shared].sum()
    files = {}
    for f in glob.glob(os.path.join(results, "pred_*seed*.npz")):
        m = re.match(r"pred_(?:(.+)_)?seed\d+\.npz", os.path.basename(f))
        files.setdefault(m.group(1) or "spec_cnn", []).append(f)
    rows, verdict_rows = [], []
    for model in PUBLISHED + EXTRA:
        if model not in files:
            continue
        ds = [np.load(f) for f in sorted(files[model])]
        corr = lambda v, split, y: np.mean([d[f"{v}__{split}_pred"] == y for d in ds], 0)
        acc, accm, cd = {}, {}, {}
        for v in ("none", "aug_wobg", "aug_full", "als"):
            if f"{v}__clean_pred" not in ds[0].files:
                continue
            c, d = corr(v, "clean", yc), corr(v, "dusty", yd)
            cd[v] = d
            acc[v] = (c.mean() * 100, d.mean() * 100)
            accm[v] = tuple(100 * sum(wi * x[y == k].mean() for wi, k in zip(w, shared)) for x, y in ((c, yc), (d, yd)))
            rows.append(dict(model=model, variant=v, seeds=len(ds), clean=acc[v][0], dusty=acc[v][1],
                             delta=acc[v][0] - acc[v][1], delta_m=accm[v][0] - accm[v][1]))
        for tag, A in (("Delta", acc), ("Delta_m", accm)):
            D = {v: A[v][0] - A[v][1] for v in A}
            t = bootstrap_test((cd["als"] - cd["aug_wobg"]) * 100, 31)
            verdict_rows.append(dict(model=model, counted=model in PUBLISHED, measure=tag,
                                     R1=D["aug_wobg"] >= 0.7 * D["none"],
                                     R2=D["aug_full"] <= 0.5 * D["none"],
                                     R3=D["als"] <= 0.5 * D["none"] and t["lo95"] > 0,
                                     delta_none=D["none"], delta_wobg=D["aug_wobg"], delta_full=D["aug_full"],
                                     delta_als=D["als"], dusty_als_minus_wobg=t["mean"]))
    acc_df, vt = pd.DataFrame(rows), pd.DataFrame(verdict_rows)
    out = os.path.join(results, "analysis_r10")
    os.makedirs(out, exist_ok=True)
    acc_df.round(2).to_csv(os.path.join(out, "accuracy.csv"), index=False)
    vt.round(2).to_csv(os.path.join(out, "per_model_verdicts.csv"), index=False)
    print("Accuracy (%) per model and defence, mean over seeds:")
    print(acc_df.round(1).to_string(index=False))
    print("\nPer-model verdicts on R1-R3:")
    print(vt.round(1).to_string(index=False))
    for tag in ("Delta", "Delta_m"):
        sub = vt[(vt.measure == tag) & vt.counted]
        n = len(sub)
        counts = {r: int(sub[r].sum()) for r in ("R1", "R2", "R3")}
        ok = n == 5 and all(c >= 4 for c in counts.values())
        print(f"\nR10 ({tag}): published models evaluated {n}/5; holds for R1 {counts['R1']}, R2 {counts['R2']}, "
              f"R3 {counts['R3']} models -> {'supported' if ok else ('not testable' if n < 5 else 'not supported')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_raman_r10")
    main(ap.parse_args().results_dir)
