#!/usr/bin/env python3
"""Kaggle/cloud orchestrator for the full study.

The notebook only needs to clone the repository and call this script. It

  1. prints the accelerator/disk environment,
  2. downloads the requested datasets (retrying each one separately),
  3. runs tuning + per-seed experiments + analyses through ``run_all.py`` with a wall-clock budget,
  4. bundles everything into a single zip under /kaggle/working.

Examples (inside a Kaggle notebook, GPU + internet enabled):

    !python kaggle/run_kaggle.py --datasets uci_har --budget-min 600
    !python kaggle/run_kaggle.py --datasets motionsense wisdm --budget-min 600
    !python kaggle/run_kaggle.py --datasets pamap2 --budget-min 480

Time budget: ``run_all.py`` stops starting new tasks when the budget is nearly spent, then runs the
analyses on whatever finished and writes the zip. Nothing is lost if the kernel hits its wall clock,
because the notebook finishes (and commits) before the limit.

With two GPUs visible (Kaggle "T4 x2") and more than one dataset, ``--parallel-datasets`` runs one
dataset per GPU (one worker each); otherwise all datasets run sequentially with ``--jobs`` workers.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def say(msg=""):
    print(msg, flush=True)


def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def env_report():
    lines = [f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"python: {sys.version.split()[0]}",
             f"cwd: {os.getcwd()}",
             f"repo: {ROOT}"]
    try:
        import torch
        lines.append(f"torch: {torch.__version__}  cuda={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            lines += [f"gpu[{i}]: {torch.cuda.get_device_name(i)}" for i in range(torch.cuda.device_count())]
    except Exception as exc:                                  # noqa: BLE001
        lines.append(f"torch: unavailable ({exc})")
    for path in (os.path.dirname(ROOT), "/kaggle/working", "/tmp"):
        try:
            free = shutil.disk_usage(path).free / 1e9
            lines.append(f"disk {path}: {free:.1f} GB free")
        except OSError:
            pass
    lines.append(f"cpu_count: {os.cpu_count()}")
    return lines


def run_cmd(cmd, env=None, label=""):
    say(f"$ {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})}, text=True)
    say(f"  [{label or cmd[1]}] exit={proc.returncode} in {fmt(time.time() - t0)}")
    return proc.returncode


def download(data_dir, datasets, attempts=3):
    """Download each dataset separately with retries; a failure does not stop the others."""
    failed = []
    for d in datasets:
        for attempt in range(1, attempts + 1):
            rc = run_cmd([sys.executable, "scripts/download_data.py", "--dest", data_dir, "--datasets", d],
                         label=f"download {d} (attempt {attempt}/{attempts})")
            if rc == 0:
                break
            if attempt < attempts:
                time.sleep(20 * attempt)
        else:
            failed.append(d)
    return failed


def run_all_cmd(args, datasets, out_dir, data_dir, zip_path, jobs, budget, extra=()):
    cmd = [sys.executable, os.path.join(ROOT, "run_all.py"),
           "--datasets", *datasets,
           "--seeds", *[str(s) for s in args.seeds],
           "--seeds-other", *[str(s) for s in args.seeds_other],
           "--out-dir", out_dir,
           "--data-dir", data_dir,
           "--jobs", str(jobs),
           "--time-budget-min", str(budget),
           "--continue-on-error"]
    if zip_path:
        cmd += ["--zip", zip_path]
    else:
        cmd += ["--no-bundle"]
    if args.quick:
        cmd.append("--quick")
    if args.skip_tune:
        cmd.append("--skip-tune")
    if args.skip_extras:
        cmd.append("--skip-extras")
    if args.force:
        cmd.append("--force")
    if args.quiet:
        cmd.append("--quiet")
    cmd += list(extra)
    return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["uci_har"], choices=["uci_har", "motionsense", "wisdm", "pamap2"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="UCI-HAR seeds")
    ap.add_argument("--seeds-other", type=int, nargs="+", default=[0, 1, 2], help="seeds for the other datasets")
    ap.add_argument("--budget-min", type=float, default=600.0,
                    help="wall-clock budget for tasks; analysis and the bundle always run afterwards")
    ap.add_argument("--jobs", type=int, default=2, help="parallel training processes on one GPU")
    ap.add_argument("--data-dir", default="/kaggle/working/data")
    ap.add_argument("--out-dir", default="/kaggle/working/out")
    ap.add_argument("--zip", default="/kaggle/working/results_bundle.zip")
    ap.add_argument("--quick", action="store_true", help="smoke test: one seed, two epochs, reduced conditions")
    ap.add_argument("--skip-tune", action="store_true")
    ap.add_argument("--skip-extras", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--parallel-datasets", action="store_true",
                    help="one dataset per GPU (needs >=2 GPUs and >1 dataset); jobs is forced to 1 per process")
    ap.add_argument("--no-parallel-datasets", dest="parallel_datasets", action="store_false")
    ap.set_defaults(parallel_datasets=True)
    args = ap.parse_args()

    if not os.path.exists(os.path.join(ROOT, "run_all.py")):
        raise SystemExit(f"run_all.py not found under {ROOT}; run this from a clone of the repository")
    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.out_dir)
    zip_path = os.path.abspath(args.zip)
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)

    T0 = time.time()
    say("=" * 100)
    say("KAGGLE STUDY RUNNER")
    for line in env_report():
        say("  " + line)
    say(f"  datasets: {args.datasets}  seeds: uci_har={args.seeds} other={args.seeds_other}  "
        f"budget: {args.budget_min:.0f} min  jobs: {args.jobs}  quick={args.quick}")
    say("=" * 100)

    status = {"start": time.strftime("%Y-%m-%d %H:%M:%S"), "datasets": args.datasets,
              "budget_min": args.budget_min, "data_dir": data_dir, "out_dir": out_dir,
              "zip": zip_path, "download_failed": [], "processes": []}

    # ---- data (one retry loop per dataset)
    say("\n[1/3] datasets")
    status["download_failed"] = download(data_dir, args.datasets)

    # ---- experiments (optionally one dataset per GPU)
    say("\n[2/3] study")
    gpus = 0
    try:
        import torch
        gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:                                          # noqa: BLE001
        pass
    use_parallel = bool(args.parallel_datasets and gpus >= 2 and len(args.datasets) > 1)
    status["parallel"] = use_parallel
    child_budget = max(5.0, args.budget_min - 10.0)
    procs = []
    if use_parallel:
        say(f"running {len(args.datasets)} dataset(s) in parallel, one per GPU ({gpus} visible)")
        for i, d in enumerate(args.datasets):
            cmd = run_all_cmd(args, [d], out_dir, data_dir, None, 1, child_budget, extra=("--skip-cross",))
            env = {"CUDA_VISIBLE_DEVICES": str(i % gpus)}
            say(f"  -> {d} on GPU {i % gpus}")
            procs.append((d, subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env}, text=True), env))
        for d, proc, env in procs:
            rc = proc.wait()
            status["processes"].append({"dataset": d, "returncode": rc, "env": env})
            say(f"  [{d}] exit={rc}")
    else:
        cmd = run_all_cmd(args, args.datasets, out_dir, data_dir, None, args.jobs, child_budget)
        rc = run_cmd(cmd, label="run_all")
        status["processes"].append({"datasets": args.datasets, "returncode": rc})

    # ---- always bundle, even after a failure or a spent budget
    say("\n[3/3] bundle")
    bundle_cmd = [sys.executable, os.path.join(ROOT, "run_all.py"),
                  "--datasets", *args.datasets, "--out-dir", out_dir, "--data-dir", data_dir,
                  "--stage", "bundle", "--zip", zip_path, "--quiet"]
    status["bundle_returncode"] = run_cmd(bundle_cmd, label="bundle")

    status["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    status["seconds"] = time.time() - T0
    status["zip_bytes"] = os.path.getsize(zip_path) if os.path.exists(zip_path) else 0
    with open(os.path.join(out_dir, "kaggle_run_status.json"), "w") as fh:
        json.dump(status, fh, indent=2)

    say("\n" + "=" * 100)
    say(f"DONE in {fmt(status['seconds'])}   zip: {zip_path} ({status['zip_bytes'] / 1e6:.1f} MB)")
    if status["download_failed"]:
        say(f"WARNING: downloads failed for: {status['download_failed']}")
    for p in status["processes"]:
        say(f"  process {p} -> see {os.path.join(out_dir, 'logs')}")
    if os.path.isdir(out_dir):
        for base, _, files in sorted(os.walk(out_dir)):
            depth = base[len(out_dir):].count(os.sep)
            if depth <= 1:
                say(f"  {os.path.relpath(base, out_dir)}/  ({len(files)} files)")
    say("=" * 100)
    # Exit 0 on purpose: the notebook should finish and commit partial results. Inspect the log summary.
    return 0


if __name__ == "__main__":
    sys.exit(main())
