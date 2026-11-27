"""Analyse the feature-space Kalman experiment (paired vs the v0 CNN baseline).

Context control: for each corrupted condition, delta_corrupt = acc(variant) - acc(v0)
is compared with the same delta on CLEAN data. (delta_corrupt - delta_clean) is the
part of the gain that cannot be explained by the variant simply being a better /
smoother classifier on clean streams.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import plot_style as pstyle
from kalmanhar import config as cfg
from kalmanhar.metrics import bootstrap_ci

RESULTS = cfg.OUT_DIR
OUT = os.path.join(RESULTS, "analysis_feature_kalman")
ORDER = ["v1_signal_kalman_fixed", "v1_signal_kalman_adaptive",
         "v2_pre_fixed_plugin", "v2_pre_adaptive_plugin", "v2_pre_fixed_e2e", "v2_pre_adaptive_e2e",
         "v3_post_fixed_plugin", "v3_post_adaptive_plugin", "v3_post_fixed_e2e", "v3_post_adaptive_e2e"]
NICE = {"v1_signal_kalman_fixed": "V1 signal, fixed", "v1_signal_kalman_adaptive": "V1 signal, adaptive",
        "v2_pre_fixed_plugin": "V2 pre-pool plug-in, fixed", "v2_pre_adaptive_plugin": "V2 pre-pool plug-in, adaptive",
        "v2_pre_fixed_e2e": "V2 pre-pool trained, fixed", "v2_pre_adaptive_e2e": "V2 pre-pool trained, adaptive",
        "v3_post_fixed_plugin": "V3 post-pool plug-in, fixed", "v3_post_adaptive_plugin": "V3 post-pool plug-in, adaptive",
        "v3_post_fixed_e2e": "V3 post-pool trained, fixed", "v3_post_adaptive_e2e": "V3 post-pool trained, adaptive",
        "v0_cnn": "V0 CNN (no Kalman)"}


def load():
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RESULTS, "fk_seed*_subject.csv")))])
    df["severity"] = df["severity"].astype(str)
    level = {(k, str(s)): i + 1 for k, ss in cfg.SEVERITIES.items() for i, s in enumerate(ss)}
    df["level"] = [0 if k == "clean" else level[(k, s)] for k, s in zip(df.corruption, df.severity)]
    return df


def main(results_dir=None):
    global RESULTS, OUT
    if results_dir:
        RESULTS, OUT = results_dir, os.path.join(results_dir, "analysis_feature_kalman")
    os.makedirs(OUT, exist_ok=True)
    df = load()
    seeds = sorted(df.seed.unique())
    ps = df.groupby(["variant", "corruption", "level", "subject"]).accuracy.mean().reset_index()
    base = ps[ps.variant == "v0_cnn"].set_index(["corruption", "level", "subject"]).accuracy
    clean_delta = {}
    for v in ORDER:
        g = ps[(ps.variant == v) & (ps.corruption == "clean")].set_index("subject").accuracy
        b = base.xs(("clean", 0)).reindex(g.index)
        clean_delta[v] = (g - b)
    rows = []
    for v in ORDER:
        for (corr, lvl), g in ps[ps.variant == v].groupby(["corruption", "level"]):
            g = g.set_index("subject").accuracy
            b = base.xs((corr, lvl)).reindex(g.index)
            d = (g - b).values
            m, lo, hi = bootstrap_ci(d, 11)
            dc = d - clean_delta[v].reindex(g.index).values            # context-controlled
            mc, loc, hic = bootstrap_ci(dc, 12)
            rows.append(dict(variant=v, corruption=corr, level=lvl, acc=float(g.mean()), base_acc=float(b.mean()),
                             delta=m, lo=lo, hi=hi, sig=bool(lo > 0 or hi < 0),
                             delta_vs_clean_delta=mc, c_lo=loc, c_hi=hic, c_sig=bool(loc > 0 or hic < 0)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "paired_vs_v0.csv"), index=False)
    sev = res[res.level == 3].pivot(index="variant", columns="corruption", values="delta").reindex(ORDER) * 100
    clean = res[res.corruption == "clean"].set_index("variant").delta.reindex(ORDER) * 100
    ctrl = res[res.level == 3].pivot(index="variant", columns="corruption", values="delta_vs_clean_delta").reindex(ORDER) * 100
    t = sev.copy()
    t.insert(0, "clean", clean)
    t.index = [NICE[i] for i in t.index]
    t.round(1).to_csv(os.path.join(OUT, "table_delta_severe.csv"))
    c = ctrl.copy()
    c.index = [NICE[i] for i in c.index]
    c.round(1).to_csv(os.path.join(OUT, "table_context_controlled_severe.csv"))
    print(f"seeds={seeds}  V0 baseline severe acc (%):")
    b0 = ps[(ps.variant == 'v0_cnn') & (ps.level.isin([0, 3]))].groupby(["corruption", "level"]).accuracy.mean() * 100
    print(b0.round(1).to_string())
    print("\nPaired delta vs V0 at severe level (accuracy points; clean column = clean data):")
    print(t.round(1).to_string())
    print("\nSame, minus the variant's own clean-data delta (context control):")
    print(c.round(1).to_string())
    s = res[(res.corruption != "clean")]
    print("\nsignificant (95% CI excludes 0) over all 12 corrupted conditions per variant: [helps/hurts]")
    for v in ORDER:
        g = s[s.variant == v]
        print(f"  {NICE[v]:34s} helps={int(((g.delta > 0) & g.sig).sum()):2d} hurts={int(((g.delta < 0) & g.sig).sum()):2d}"
              f"   after context control: helps={int(((g.delta_vs_clean_delta > 0) & g.c_sig).sum()):2d}"
              f" hurts={int(((g.delta_vs_clean_delta < 0) & g.c_sig).sum()):2d}")
    # figure: delta heatmap vs V0
    cols = [("clean", 0)] + [(k, l) for k in ("awgn", "drift", "spikes", "dropout") for l in (1, 2, 3)]
    short = {"clean": "Clean", "awgn": "Noise", "drift": "Drift", "spikes": "Spike", "dropout": "Miss"}
    M = np.full((len(ORDER), len(cols)), np.nan)
    SG = np.zeros_like(M, bool)
    for i, v in enumerate(ORDER):
        for j, (k, l) in enumerate(cols):
            r = res[(res.variant == v) & (res.corruption == k) & (res.level == l)]
            if len(r):
                M[i, j], SG[i, j] = r.delta.iloc[0] * 100, r.sig.iloc[0]
    pstyle.use()
    fig, ax = plt.subplots(figsize=(pstyle.TEXT, 2.6))
    ax.grid(False)
    vmax = np.nanmax(np.abs(M))
    im = ax.imshow(M, cmap=pstyle.DIVERGING, norm=pstyle.delta_norm(vmax), aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{short[k]} L{l}" for k, l in cols], rotation=45, ha="right")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([NICE[v] for v in ORDER])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.1f}" + ("*" if SG[i, j] else ""), ha="center", va="center", fontsize=5.5,
                        color="white" if abs(M[i, j]) > 0.6 * vmax else "#222222")
    for y in (1.5, 5.5):
        ax.axhline(y, color="#333333", lw=0.6)
    fig.colorbar(im, ax=ax, pad=0.01, label="$\\Delta$ vs plain CNN (pts); * CI excl. 0")
    fig.tight_layout()
    pstyle.savefig(fig, os.path.join(OUT, "fig_kf_delta_heatmap"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=cfg.OUT_DIR)
    main(ap.parse_args().results_dir)
