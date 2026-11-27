"""Verdicts on docs/predictions_pamap2_handedness.md (frozen) from experiments/run_handedness.py outputs."""
import argparse
import glob
import os

import pandas as pd


def main(results):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(results, "hand_seed*.csv")))])
    A = df.groupby(["variant", "subject"]).accuracy.mean().unstack() * 100
    A["right (102, 105)"] = A[[102, 105]].mean(1)
    A["gap"] = A["right (102, 105)"] - A[108]
    n = A.loc["none"]
    v = []

    def add(h, ok, d):
        v.append(dict(prediction=h, verdict="supported" if ok else "not supported", detail=d))

    add("H1", A.loc["mag_hand", 108] >= n[108] + 10, f"subject 108: mag_hand {A.loc['mag_hand', 108]:.1f} vs none {n[108]:.1f} (+10 needed)")
    add("H2", A.loc["mag_hand", "right (102, 105)"] >= n["right (102, 105)"] - 3,
        f"right-handed: mag_hand {A.loc['mag_hand', 'right (102, 105)']:.1f} vs none {n['right (102, 105)']:.1f} (at most -3)")
    add("H3", A.loc["aug_flip", 108] >= n[108] + 10, f"subject 108: aug_flip {A.loc['aug_flip', 108]:.1f} vs none {n[108]:.1f} (+10 needed)")
    add("H4", A.loc["aug_rot", 108] < n[108] + 5, f"subject 108: aug_rot {A.loc['aug_rot', 108]:.1f} vs none {n[108]:.1f} (below +5 predicted)")
    add("H5", A.loc["mag_hand", "gap"] <= 0.5 * n["gap"], f"gap right - 108: mag_hand {A.loc['mag_hand', 'gap']:.1f} vs none {n['gap']:.1f}")
    vt = pd.DataFrame(v)
    out = os.path.join(results, "analysis")
    os.makedirs(out, exist_ok=True)
    A.round(2).to_csv(os.path.join(out, "accuracy_by_subject.csv"))
    vt.to_csv(os.path.join(out, "verdicts.csv"), index=False)
    print(f"seeds={sorted(df.seed.unique())}. Accuracy (%) by test subject (108 is left-handed):")
    print(A.round(1).to_string())
    print("\nVerdicts:")
    print(vt.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_handedness")
    main(ap.parse_args().results_dir)
