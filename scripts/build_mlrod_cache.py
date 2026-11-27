"""Read the 41 MLROD CSV files once and write data/mlrod_cache.npz (common grid, float32).

    python3 scripts/build_mlrod_cache.py --root data/mlrod --out data/mlrod_cache.npz
"""
import argparse

from kalmanhar import raman

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/mlrod")
    ap.add_argument("--out", default="data/mlrod_cache.npz")
    a = ap.parse_args()
    raman.build_cache(a.root, a.out)
