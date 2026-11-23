#!/usr/bin/env python3
"""Merge per-phase result bundles (from separate Kaggle runs) into one results tree.

    python scripts/merge_results.py --zips results_bundle_uci.zip results_bundle_ms_wisdm.zip results_bundle_pamap2.zip
    python scripts/merge_results.py --zips ... --dest results --analyse

Each bundle contains ``<prefix>/<dataset>/...``. This script copies every ``<dataset>/...`` subtree
into ``<dest>/<dataset>/...`` (overwriting duplicates) and, with ``--analyse``, regenerates each
dataset's summary and the cross-dataset tables afterwards.
"""
import argparse
import glob
import os
import subprocess
import sys
import zipfile

DATASETS = ("uci_har", "motionsense", "wisdm", "pamap2")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def merge_zip(path, dest):
    copied = set()
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            parts = name.split("/")
            if not parts or parts[-1] == "":
                continue
            hit = next((i for i, p in enumerate(parts) if p in DATASETS), None)
            if hit is None:
                continue
            rel = os.path.join(*parts[hit:])
            target = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(name) as src, open(target, "wb") as out:
                out.write(src.read())
            copied.add(rel.split(os.sep)[0])
    return sorted(copied)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", nargs="+", required=True, help="result bundles from the phases (or globs)")
    ap.add_argument("--dest", default="results", help="merged results root")
    ap.add_argument("--analyse", action="store_true", help="regenerate summaries and cross-dataset tables")
    args = ap.parse_args()

    paths = []
    for pattern in args.zips:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches or [pattern])
    dest = os.path.abspath(args.dest)
    os.makedirs(dest, exist_ok=True)
    for path in paths:
        if not os.path.exists(path):
            sys.exit(f"missing bundle: {path}")
        found = merge_zip(path, dest)
        print(f"{path}: merged {found}")
    for d in DATASETS:
        n = len(glob.glob(os.path.join(dest, d, "grid_seed*_subject.csv")))
        if n:
            print(f"  {d}: {n} grid seed file(s)")
    if args.analyse:
        for d in DATASETS:
            if os.path.isdir(os.path.join(dest, d)):
                subprocess.run([sys.executable, "-m", "analysis.summary", "--results-dir", os.path.join(dest, d)],
                               cwd=ROOT, check=False)
        subprocess.run([sys.executable, "-m", "analysis.cross_dataset", "--results-root", dest],
                       cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
