"""Download and verify the datasets: UCI-HAR, MotionSense, WISDM, PAMAP2.

  uci_har      https://archive.ics.uci.edu/dataset/240   (CC BY 4.0; nested zip)
  motionsense  https://github.com/mmalekzadeh/motion-sense (A_DeviceMotion_data.zip)
  wisdm        https://www.cis.fordham.edu/wisdm/dataset.php  (WISDM v1.1 raw, tar.gz)
  pamap2       https://archive.ics.uci.edu/dataset/231   (CC BY 4.0; ~690 MB, nested zip)

    python scripts/download_data.py                       # all four into ./data
    python scripts/download_data.py --datasets uci_har    # just one
"""
import argparse
import glob
import io
import os
import sys
import tarfile
import urllib.request
import zipfile

URLS = {
    "uci_har": "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
    "motionsense": "https://github.com/mmalekzadeh/motion-sense/raw/master/data/A_DeviceMotion_data.zip",
    "wisdm": "https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz",
    "pamap2": "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip",
}
EXPECTED = {"train": 7352, "test": 2947}          # UCI-HAR window counts


def is_ready(root):
    """UCI-HAR check (kept for backwards compatibility)."""
    try:
        return all(sum(1 for _ in open(os.path.join(root, s, f"y_{s}.txt"))) == n for s, n in EXPECTED.items()) \
            and os.path.exists(os.path.join(root, "train", "Inertial Signals", "body_acc_x_train.txt"))
    except OSError:
        return False


def ready(name, dest):
    if name == "uci_har":
        return is_ready(os.path.join(dest, "UCI HAR Dataset"))
    if name == "motionsense":
        return len(glob.glob(os.path.join(dest, "motionsense", "A_DeviceMotion_data", "*_*", "sub_*.csv"))) >= 300
    if name == "wisdm":
        return os.path.exists(os.path.join(dest, "wisdm", "WISDM_ar_v1.1", "WISDM_ar_v1.1_raw.txt"))
    if name == "pamap2":
        return len(glob.glob(os.path.join(dest, "pamap2", "PAMAP2_Dataset", "Protocol", "subject*.dat"))) == 9
    raise ValueError(name)


def fetch(url):
    print(f"downloading {url} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "kalmanhar-data-fetch"})
    blob = urllib.request.urlopen(req, timeout=900).read()
    print(f"  {len(blob)/1e6:.1f} MB", flush=True)
    return blob


def get(name, dest):
    if ready(name, dest):
        print(f"{name}: already present", flush=True)
        return
    blob = fetch(URLS[name])
    if name == "uci_har":
        os.makedirs(dest, exist_ok=True)
        outer = zipfile.ZipFile(io.BytesIO(blob))
        for n in outer.namelist():
            if n.endswith("UCI HAR Dataset.zip"):                 # nested archive
                zipfile.ZipFile(io.BytesIO(outer.read(n))).extractall(dest)
                break
        else:
            outer.extractall(dest)
    elif name == "motionsense":
        target = os.path.join(dest, "motionsense")
        os.makedirs(target, exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(blob))
        z.extractall(target, members=[m for m in z.namelist() if m.startswith("A_DeviceMotion_data/")])
    elif name == "wisdm":
        target = os.path.join(dest, "wisdm")
        os.makedirs(target, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
            t.extractall(target)
    elif name == "pamap2":
        target = os.path.join(dest, "pamap2")
        os.makedirs(target, exist_ok=True)
        outer = zipfile.ZipFile(io.BytesIO(blob))
        for n in outer.namelist():
            if n.endswith("PAMAP2_Dataset.zip"):
                inner = zipfile.ZipFile(io.BytesIO(outer.read(n)))
                inner.extractall(target, members=[m for m in inner.namelist() if "/Protocol/" in m])
                break
        else:
            outer.extractall(target)
    if not ready(name, dest):
        sys.exit(f"{name}: verification failed after download (check the layout under {dest})")
    print(f"{name}: ready", flush=True)


def main(dest="data", datasets=("uci_har", "motionsense", "wisdm", "pamap2")):
    for name in datasets:
        get(name, dest)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data")
    ap.add_argument("--datasets", nargs="+", default=["uci_har", "motionsense", "wisdm", "pamap2"], choices=list(URLS))
    a = ap.parse_args()
    main(a.dest, a.datasets)
