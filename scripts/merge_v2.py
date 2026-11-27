"""Assemble the v2 result set from the Kaggle runs (no training, file copies and row replacement only).

Per dataset:
  * feature Kalman, noise-aware, controls, best pipeline: the original study runs (commit e090241).
  * main grid (16 filters, continuous-recording corruption) and held-out corruption: the extended runs.
  * kalman_rts rows of the extended grid are replaced by the RTS-fix run (the extended runs had a smoother bug).

Usage: python3 scripts/merge_v2.py --chain results_kaggle/chain --out results_kaggle/v2
"""
import argparse
import glob
import json
import os
import shutil

import pandas as pd

ORIGINAL = {"uci_har": "results_kaggle/uci_har/extracted/out/uci_har",
            "motionsense": "results_kaggle/motionsense_wisdm/extracted/out/motionsense",
            "wisdm": "results_kaggle/motionsense_wisdm/extracted/out/wisdm",
            "pamap2": "{chain}/pamap2/out/pamap2"}
EXTENDED = {"uci_har": "{chain}/e1_uci/out/uci_har",
            "motionsense": "{chain}/e2_ms_wisdm/out/motionsense",
            "wisdm": "{chain}/e2_ms_wisdm/out/wisdm",
            "pamap2": "{chain}/e3_pamap2/out/pamap2"}
RTS_FIX = "{chain}/rts_fix/out/{ds}"
FIXED_PREP = "kalman_rts"


def main(chain, out):
    for ds in ORIGINAL:
        orig, ext = ORIGINAL[ds].format(chain=chain), EXTENDED[ds].format(chain=chain)
        rts = RTS_FIX.format(chain=chain, ds=ds)
        if not os.path.isdir(ext):
            print(f"{ds}: no extended run at {ext}, skipping")
            continue
        dst = os.path.join(out, ds)
        os.makedirs(dst, exist_ok=True)
        for f in glob.glob(os.path.join(orig, "*")):
            name = os.path.basename(f)
            if os.path.isfile(f) and not name.startswith(("grid_", "results_summary", "tuned_params")):
                shutil.copy2(f, dst)
        for f in glob.glob(os.path.join(ext, "grid_seed*.csv")) + glob.glob(os.path.join(ext, "ho_seed*.csv")):
            shutil.copy2(f, dst)
        tuned = json.load(open(os.path.join(ext, "tuned_params.json")))
        if os.path.isdir(rts):
            n = 0
            for f in glob.glob(os.path.join(rts, "grid_seed*.csv")):
                target = os.path.join(dst, os.path.basename(f))
                if not os.path.exists(target):
                    continue
                old, new = pd.read_csv(target), pd.read_csv(f)
                merged = pd.concat([old[old.prep != FIXED_PREP], new[new.prep == FIXED_PREP]])
                merged.to_csv(target, index=False)
                n += 1
            tuned["best"][FIXED_PREP] = json.load(open(os.path.join(rts, "tuned_params.json")))["best"][FIXED_PREP]
            print(f"{ds}: replaced {FIXED_PREP} rows in {n} grid files")
        json.dump(tuned, open(os.path.join(dst, "tuned_params.json"), "w"), indent=2)
        print(f"{ds}: {len(os.listdir(dst))} files -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", default="results_kaggle/chain")
    ap.add_argument("--out", default="results_kaggle/v2")
    a = ap.parse_args()
    main(a.chain, a.out)
