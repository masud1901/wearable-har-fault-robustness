"""Verdicts on the frozen predictions (docs/predictions_raman.md) from experiments/run_raman.py outputs.

Every threshold below is copied from the frozen document; nothing here is tuned on results.
Per spectrum, correctness is averaged over seeds; accuracies are means over spectra.
Delta  = accuracy(clean) - accuracy(dusty)                  (pre-registered)
Delta_m = the same with per-class accuracies weighted by clean counts, over classes with >= 50 spectra
          in both test sets                                   (note N1, fixed before any results)
Strata: rank-based quintiles of each severity index over the pooled clean and dusty test spectra.

Writes <results>/analysis/{accuracy.csv, verdicts.csv, verdicts.md, strata.csv, unknown_predictions.csv}.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from kalmanhar import raman as R
from kalmanhar.metrics import bootstrap_test

KF = ("kf_fixed", "kf_adaptive", "kf_rts")


def quintiles(values):
    r = pd.Series(values).rank(method="first").to_numpy()
    return np.minimum((5 * (r - 1) / len(r)).astype(int), 4) + 1          # 1..5


def main(results):
    out = os.path.join(results, "analysis")
    os.makedirs(out, exist_ok=True)
    sev = np.load(os.path.join(results, "severity.npz"))
    yc, yd = sev["clean_y"], sev["dusty_y"]
    files = sorted(glob.glob(os.path.join(results, "pred_seed*.npz")))
    seeds = [np.load(f) for f in files]
    variants = sorted({k.split("__")[0] for k in seeds[0].files})
    corr = {}                                  # variant -> split -> seed-averaged correctness per spectrum
    sim = {}
    for v in variants:
        corr[v] = {s: np.mean([d[f"{v}__{s}_pred"] == y for d in seeds], 0) for s, y in (("clean", yc), ("dusty", yd))}
        sim[v] = {s: np.mean([d[f"{v}__{s}_sim"] for d in seeds], 0) for s in ("clean", "dusty")}

    nc, nd = np.bincount(yc, minlength=15), np.bincount(yd, minlength=15)
    shared = [c for c in range(15) if nc[c] >= 50 and nd[c] >= 50]
    w = nc[shared] / nc[shared].sum()

    def acc_m(v, split, y, idx=None):
        c = corr[v][split] if idx is None else corr[v][split][idx]
        yy = y if idx is None else y[idx]
        return float(sum(wi * c[yy == k].mean() for wi, k in zip(w, shared)))

    rows = []
    for v in variants:
        a_c, a_d = corr[v]["clean"].mean() * 100, corr[v]["dusty"].mean() * 100
        m_c, m_d = acc_m(v, "clean", yc) * 100, acc_m(v, "dusty", yd) * 100
        rows.append(dict(variant=v, clean=a_c, dusty=a_d, delta=a_c - a_d, clean_m=m_c, dusty_m=m_d, delta_m=m_c - m_d,
                         val=float(np.mean([d[f"{v}__val_acc"] for d in seeds])) * 100))
    acc = pd.DataFrame(rows).set_index("variant")
    acc.round(2).to_csv(os.path.join(out, "accuracy.csv"))

    # bootstrap interval for each Delta (independent resampling of clean and dusty spectra)
    rng = np.random.default_rng(0)
    ci = {}
    for v in variants:
        bc = rng.choice(corr[v]["clean"], (2000, len(yc))).mean(1)
        bd = rng.choice(corr[v]["dusty"], (2000, len(yd))).mean(1)
        ci[v] = np.percentile((bc - bd) * 100, [2.5, 97.5])

    # ---- strata (pooled quintiles)
    q = {k: quintiles(np.r_[sev[f"clean_{k}"], sev[f"dusty_{k}"]]) for k in ("background", "snr", "cosmic")}
    qc = {k: q[k][:len(yc)] for k in q}
    qd = {k: q[k][len(yc):] for k in q}
    strata = []
    for v in variants:
        for k in q:
            for split, qq, n in (("clean", qc[k], len(yc)), ("dusty", qd[k], len(yd))):
                for s in range(1, 6):
                    m = qq == s
                    if m.sum():
                        strata.append(dict(variant=v, index=k, split=split, quintile=s, n=int(m.sum()),
                                           acc=corr[v][split][m].mean() * 100, sim=sim[v][split][m].mean()))
    st = pd.DataFrame(strata)
    st.round(3).to_csv(os.path.join(out, "strata.csv"), index=False)
    S = lambda v, k, split, s: st[(st.variant == v) & (st["index"] == k) & (st.split == split) & (st.quintile == s)].acc.iloc[0]

    has = lambda *vs: all(x in variants for x in vs)
    verdicts = []

    def verdict(rid, ok, detail, testable=True):
        verdicts.append(dict(prediction=rid, verdict="not testable" if not testable else
                             ("supported" if ok else "not supported"), detail=detail))

    for tag, col in (("", "delta"), (" (Delta_m)", "delta_m")):
        D = acc[col]
        r0 = D["none"] >= 5
        verdict("R0" + tag, r0, f"Delta(none) = {D['none']:.2f} (>= 5 required)")
        if has("aug_wobg"):
            verdict("R1" + tag, D["aug_wobg"] >= 0.7 * D["none"],
                    f"Delta(aug w/o bg) = {D['aug_wobg']:.2f} vs 0.7 x Delta(none) = {0.7 * D['none']:.2f}", r0)
        if has("aug_full"):
            verdict("R2" + tag, D["aug_full"] <= 0.5 * D["none"],
                    f"Delta(full aug) = {D['aug_full']:.2f} vs 0.5 x Delta(none) = {0.5 * D['none']:.2f}", r0)
        if has("als", "aug_wobg"):
            t = bootstrap_test((corr["als"]["dusty"] - corr["aug_wobg"]["dusty"]) * 100, 31)
            ok = D["als"] <= 0.5 * D["none"] and t["lo95"] > 0
            verdict("R3" + tag, ok, f"Delta(ALS) = {D['als']:.2f} vs 0.5 x Delta(none) = {0.5 * D['none']:.2f}; "
                    f"dusty ALS - aug w/o bg = {t['mean']:+.2f} [{t['lo95']:+.2f}, {t['hi95']:+.2f}] pts", r0)
        if has("als", *KF):
            best_kf = max(acc.loc[k, "dusty"] for k in KF)
            verdict("R4" + tag, acc.loc["als", "dusty"] - best_kf >= 3,
                    f"dusty ALS {acc.loc['als', 'dusty']:.2f} vs best Kalman {best_kf:.2f}", r0)
        if has("aug_wobg_als", "als", "aug_wobg"):
            verdict("R11" + tag, D["aug_wobg_als"] <= min(D["als"], D["aug_wobg"]) + 1,
                    f"Delta(aug w/o bg + ALS) = {D['aug_wobg_als']:.2f} vs min(ALS {D['als']:.2f}, aug w/o bg {D['aug_wobg']:.2f}) + 1")

    gaps = {v: S(v, "cosmic", "clean", 5) - S(v, "cosmic", "clean", 1) for v in variants}
    verdict("R5", all(abs(g) < 3 for g in gaps.values()),
            "highest - lowest cosmic-ray quintile, clean test: " + ", ".join(f"{v} {g:+.1f}" for v, g in gaps.items()))
    if has("savgol", "kf_rts"):
        fall = {v: S(v, "snr", "clean", 5) - S(v, "snr", "clean", 1) for v in ("none", "savgol", "kf_rts")}
        verdict("R6", fall["none"] > 0 and min(fall["savgol"], fall["kf_rts"]) <= 0.7 * fall["none"],
                "accuracy fall from highest to lowest SNR quintile: " + ", ".join(f"{v} {x:.2f}" for v, x in fall.items()))
    if has("als"):
        verdict("R7", acc.loc["als", "clean"] >= acc.loc["none", "clean"] - 2,
                f"clean ALS {acc.loc['als', 'clean']:.2f} vs none {acc.loc['none', 'clean']:.2f}")
    cells = st[st["index"] == "background"]
    rho = spearmanr(cells.sim, cells.acc)[0]
    verdict("R8", rho >= 0.5, f"Spearman rho = {rho:.3f} over {len(cells)} cells (variant x test set x background quintile)")
    if has("als", "aug_full", "aug_wobg"):
        def fp(v):
            for s in range(1, 6):
                if S(v, "background", "dusty", s) < acc.loc[v, "clean"] - 10:
                    return s
            return 6
        f = {v: fp(v) for v in ("none", "aug_wobg", "als", "aug_full")}
        verdict("R9", min(f["als"], f["aug_full"]) > max(f["none"], f["aug_wobg"]),
                "failure quintile (6 = never): " + ", ".join(f"{v} {x}" for v, x in f.items()))
    verdicts.append(dict(prediction="R10", verdict="not run yet", detail="published Raman models not yet evaluated"))

    vt = pd.DataFrame(verdicts)
    vt.to_csv(os.path.join(out, "verdicts.csv"), index=False)
    with open(os.path.join(out, "verdicts.md"), "w") as fh:
        fh.write(f"Seeds: {len(seeds)}. Composition-matched classes (N1): {[R.CLASSES[c] for c in shared]}.\n\n")
        fh.write("| Prediction | Verdict | Detail |\n|---|---|---|\n")
        for r in verdicts:
            fh.write(f"| {r['prediction']} | {r['verdict']} | {r['detail']} |\n")
    ex = json.loads(str(sev["excluded"]))
    unk = pd.DataFrame({v: pd.Series(np.concatenate([d[f"{v}__unknown_pred"] for d in seeds])).map(R.CLASSES)
                        .value_counts(normalize=True).round(3) for v in variants}).fillna(0)
    unk.to_csv(os.path.join(out, "unknown_predictions.csv"))

    print(f"seeds={len(seeds)}; excluded test spectra: {ex}")
    print("\nAccuracy (%) and dust drop; Delta 95% CI in brackets:")
    show = acc.copy()
    show["delta_ci"] = [f"[{ci[v][0]:+.1f}, {ci[v][1]:+.1f}]" for v in show.index]
    print(show.round(2).to_string())
    print("\nVerdicts:")
    print(vt.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_raman")
    main(ap.parse_args().results_dir)
