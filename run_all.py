#!/usr/bin/env python3
"""Run the whole study in one go and bundle the results into a single zip.

    python run_all.py                  # full study (several hours on one GPU)
    python run_all.py --quick          # smoke test of every stage (minutes)

Stages (each resumable: finished per-seed outputs are skipped unless --force):
  0  download UCI-HAR
  1  tune preprocessing (validation subjects only)  ||  training-free controls + literature final-fit
  2  main grid, feature-space Kalman, noise-aware training (per-seed tasks over `--jobs` workers)
  3  analyses, figures, tables, results_summary.md
  4  results_bundle.zip  (CSV / figures / tables / logs / environment; no models, no data)
"""
import argparse
import concurrent.futures as cf
import os
import platform
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(cmd, log_path, env=None):
    t0 = time.time()
    with open(log_path, "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        rc = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    status = "ok" if rc == 0 else f"FAILED (exit {rc})"
    print(f"  [{time.strftime('%H:%M:%S')}] {' '.join(cmd[2:])[:70]:70s} {status} ({time.time()-t0:.0f}s)", flush=True)
    if rc != 0:
        raise RuntimeError(f"command failed, see {log_path}: {' '.join(cmd)}")


def environment(out_dir):
    lines = [f"date: {time.strftime('%Y-%m-%d %H:%M:%S')}", f"python: {platform.python_version()}",
             f"platform: {platform.platform()}"]
    try:
        import torch
        lines += [f"torch: {torch.__version__}", f"cuda: {torch.cuda.is_available()}"]
        if torch.cuda.is_available():
            lines.append(f"gpu: {torch.cuda.get_device_name(0)}")
    except ImportError:
        pass
    for mod in ("numpy", "scipy", "sklearn", "pandas", "pywt"):
        try:
            lines.append(f"{mod}: {__import__(mod).__version__}")
        except Exception:
            pass
    try:
        lines.append("git commit: " + subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                                               stderr=subprocess.DEVNULL).strip())
    except Exception:
        lines.append("git commit: unknown")
    open(os.path.join(out_dir, "environment.txt"), "w").write("\n".join(lines) + "\n")


def bundle(out_dir, zip_path):
    keep = (".csv", ".json", ".png", ".pdf", ".tex", ".md", ".txt", ".log")
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(out_dir):
            for f in sorted(files):
                if f.endswith(keep):
                    z.write(os.path.join(base, f), os.path.relpath(os.path.join(base, f), os.path.dirname(out_dir)))
                    n += 1
    print(f"bundled {n} files -> {zip_path} ({os.path.getsize(zip_path)/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=2, help="parallel workers on the one GPU (Colab has 2 CPU cores)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 1 epoch, reduced conditions")
    ap.add_argument("--skip-tune", action="store_true", help="use configs/tuned_params.json instead of re-tuning")
    ap.add_argument("--skip-extras", action="store_true", help="skip noise-aware training")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--zip", default="results_bundle.zip")
    args = ap.parse_args()
    out = os.path.join(ROOT, args.out_dir)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    seeds = [0] if args.quick else args.seeds
    py = sys.executable
    q = ["--quick", "--epochs", "1"] if args.quick else []
    f = ["--force"] if args.force else []
    log = lambda name: os.path.join(out, "logs", f"{name}.log")
    t0 = time.time()

    print("== stage 0: data")
    run([py, "scripts/download_data.py", "--dest", os.path.join(ROOT, "data")], log("download"))

    print("== stage 1: tuning || controls + literature final-fit")
    sd = [str(s) for s in seeds]
    tune = [py, "-m", "experiments.tune_preprocess", "--out-dir", out] + (["--epochs", "1"] if args.quick else [])
    if args.quick:
        tune += ["--only", "butterworth"]
    side = [[py, "-m", "experiments.run_control", "--out-dir", out, "--seeds", *sd] + q + f,
            [py, "-m", "experiments.run_literature", "--out-dir", out, "--seeds", *sd] + f
            + (["--skip-svm"] if args.quick else [])]
    with cf.ThreadPoolExecutor(max_workers=max(1, min(args.jobs, 2))) as ex:
        futs = []
        if not args.skip_tune:
            futs.append(ex.submit(run, tune, log("tune")))
        futs.append(ex.submit(lambda: [run(c, log(c[2].split(".")[-1])) for c in side]))
        for fu in futs:
            fu.result()

    print(f"== stage 2: grid, feature-space Kalman, noise-aware ({args.jobs} workers)")
    tasks = []                                     # (log name, command); longest first for better packing
    for s in sd:
        tasks.append((f"feature_kalman_seed{s}", [py, "-m", "experiments.run_feature_kalman", "--out-dir", out, "--seeds", s] + q + f))
        if not args.skip_extras:
            tasks.append((f"noiseaware_seed{s}", [py, "-m", "experiments.run_noiseaware", "--out-dir", out, "--seeds", s] + q + f))
        tasks.append((f"grid_seed{s}", [py, "-m", "experiments.run_grid", "--out-dir", out, "--seeds", s] + q + f))
    with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for fu in [ex.submit(run, cmd, log(name)) for name, cmd in tasks]:
            fu.result()

    print("== stage 3: analysis")
    environment(out)
    analyses = ["analyze_grid", "analyze_feature_kalman", "analyze_control", "analyze_literature"]
    if not args.skip_extras:
        analyses.append("analyze_noiseaware")
    for mod in analyses + ["summary"]:             # summary last: it reads every other table
        run([py, "-m", f"analysis.{mod}", "--results-dir", out], log(f"analysis_{mod}"))

    print("== stage 4: bundle")
    bundle(out, os.path.join(ROOT, args.zip))
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
