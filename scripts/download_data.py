"""Download and verify the UCI-HAR dataset (raw inertial signals + official split).

Source: https://archive.ics.uci.edu/dataset/240 (CC BY 4.0). The archive nests a second zip.
"""
import argparse
import io
import os
import sys
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
EXPECTED = {"train": 7352, "test": 2947}


def is_ready(root):
    try:
        return all(sum(1 for _ in open(os.path.join(root, s, f"y_{s}.txt"))) == n for s, n in EXPECTED.items()) \
            and os.path.exists(os.path.join(root, "train", "Inertial Signals", "body_acc_x_train.txt"))
    except OSError:
        return False


def main(dest="data"):
    root = os.path.join(dest, "UCI HAR Dataset")
    if is_ready(root):
        print(f"UCI-HAR already present: {root}")
        return root
    os.makedirs(dest, exist_ok=True)
    print(f"downloading {URL} ...", flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "kalmanhar-data-fetch"})
    blob = urllib.request.urlopen(req, timeout=300).read()
    print(f"  {len(blob)/1e6:.1f} MB", flush=True)
    outer = zipfile.ZipFile(io.BytesIO(blob))
    for name in outer.namelist():
        if name.endswith("UCI HAR Dataset.zip"):                  # nested archive
            zipfile.ZipFile(io.BytesIO(outer.read(name))).extractall(dest)
            break
    else:
        outer.extractall(dest)
    if not is_ready(root):
        sys.exit(f"Dataset verification failed (expected {EXPECTED} windows) under {root}")
    print(f"UCI-HAR ready: {root} ({EXPECTED['train']} train / {EXPECTED['test']} test windows)")
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data")
    main(ap.parse_args().dest)
