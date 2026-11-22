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

Everything is streamed live: each output line is prefixed with the task name, a heartbeat every
minute shows what is running, and progress/ETA are printed as tasks finish. Full logs: <out-dir>/logs/.
"""
import argparse
import concurrent.futures as cf
import os
import platform
import subprocess
import sys
import threading
import time
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
LOCK = threading.Lock()
RUNNING = {}          # name -> {"start": t, "last": str}
DONE = {"n": 0, "total": 0, "secs": []}
T0 = time.time()
QUIET = False
NOISE = ("Warning", "warnings.warn", "UserWarning", "FutureWarning")


def stamp():
    return time.strftime("%H:%M:%S")


def say(msg=""):
    with LOCK:
        print(msg, flush=True)


def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def run(cmd, name, desc, log_path):
    """Run `cmd`, streaming every output line live with a [name] prefix; also saved to log_path."""
    t0 = time.time()
    RUNNING[name] = {"start": t0, "last": "starting ..."}
    say(f"{stamp()} >> START  [{name}] {desc}")
    with open(log_path, "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        for line in proc.stdout:
            log.write(line)
            line = line.rstrip()
            if not line.strip() or any(w in line for w in NOISE):
                continue
            RUNNING[name]["last"] = line.strip()[:110]
            if not QUIET:
                say(f"{stamp()} [{name}] {line}")
        rc = proc.wait()
    RUNNING.pop(name, None)
    dur = time.time() - t0
    DONE["n"] += 1
    DONE["secs"].append(dur)
    if rc != 0:
        say(f"{stamp()} !! FAILED [{name}] exit code {rc}. See {log_path}")
        raise RuntimeError(f"[{name}] failed, see {log_path}")
    say(f"{stamp()} << DONE   [{name}] in {fmt(dur)}   (progress {DONE['n']}/{DONE['total']} tasks, "
        f"elapsed {fmt(time.time() - T0)})")
    return rc


def heartbeat(stop, every=60):
    while not stop.wait(every):
        if not RUNNING:
            continue
        lines = [f"{stamp()} .. still running (total elapsed {fmt(time.time() - T0)}, "
                 f"{DONE['n']}/{DONE['total']} tasks done):"]
        for n, st in list(RUNNING.items()):
            lines.append(f"       - [{n}] running {fmt(time.time() - st['start'])}; last: {st['last']}")
        if DONE["secs"] and DONE["total"] > DONE["n"]:
            avg = sum(DONE["secs"]) / len(DONE["secs"])
            lines.append(f"       rough ETA for remaining tasks: ~{fmt(avg * (DONE['total'] - DONE['n']) / max(1, len(RUNNING)))}")
        say("\n".join(lines))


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
    return lines


def bundle(out_dir, zip_path):
    keep = (".csv", ".json", ".png", ".pdf", ".tex", ".md", ".txt", ".log")
    n = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(out_dir):
            for f in sorted(files):
                if f.endswith(keep):
                    z.write(os.path.join(base, f), os.path.relpath(os.path.join(base, f), os.path.dirname(out_dir)))
                    n += 1
    say(f"bundled {n} files -> {zip_path} ({os.path.getsize(zip_path)/1e6:.1f} MB)")


def banner(title, text=""):
    say("\n" + "=" * 100 + f"\n{stamp()} {title}\n" + (text + "\n" if text else "") + "=" * 100)


def main():
    global QUIET
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=2, help="parallel workers on the one GPU (Colab has 2 CPU cores)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 1 epoch, reduced conditions")
    ap.add_argument("--skip-tune", action="store_true", help="use configs/tuned_params.json instead of re-tuning")
    ap.add_argument("--skip-extras", action="store_true", help="skip noise-aware training")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="only task start/finish lines and heartbeats")
    ap.add_argument("--zip", default="results_bundle.zip")
    args = ap.parse_args()
    QUIET = args.quiet
    out = os.path.join(ROOT, args.out_dir)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    seeds = [0] if args.quick else args.seeds
    py = sys.executable
    q = ["--quick", "--epochs", "1"] if args.quick else []
    f = ["--force"] if args.force else []
    log = lambda name: os.path.join(out, "logs", f"{name}.log")
    sd = [str(s) for s in seeds]

    banner("STUDY: Kalman filtering for robust wearable activity recognition (UCI-HAR)",
           f"mode={'QUICK smoke test' if args.quick else 'FULL'}  seeds={seeds}  parallel workers={args.jobs}  results dir={out}")
    for line in environment(out):
        say("  " + line)
    say("  (output lines below are prefixed with the task that printed them; a heartbeat appears every minute)")

    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()

    # ---- stage 0
    banner("STAGE 0/4: dataset", "Download UCI-HAR (7,352 train + 2,947 test windows) and verify it.")
    DONE["total"] += 1
    run([py, "scripts/download_data.py", "--dest", os.path.join(ROOT, "data")], "download", "download + verify UCI-HAR", log("download"))

    # ---- stage 1
    banner("STAGE 1/4: tuning  ||  controls + literature final-fit   (two things run side by side)",
           "tune     : choose Butterworth cutoff, Kalman Q/R/gate, wavelet level on VALIDATION subjects (~30 small CNN trainings)\n"
           "control  : training-free temporal-smoothing controls on a clean-trained CNN, per seed\n"
           "literature: refit RF/CNN/CNN-LSTM on all 21 training subjects + 561-feature SVM, to compare with published numbers")
    tune = [py, "-m", "experiments.tune_preprocess", "--out-dir", out] + (["--epochs", "1", "--only", "butterworth"] if args.quick else [])
    side = [("control", "training-free smoothing controls (all seeds)",
             [py, "-m", "experiments.run_control", "--out-dir", out, "--seeds", *sd] + q + f),
            ("literature", "final-fit + SVM benchmark (all seeds)",
             [py, "-m", "experiments.run_literature", "--out-dir", out, "--seeds", *sd] + f + (["--skip-svm"] if args.quick else []))]
    DONE["total"] += len(side) + (0 if args.skip_tune else 1)
    with cf.ThreadPoolExecutor(max_workers=max(1, min(args.jobs, 2))) as ex:
        futs = []
        if not args.skip_tune:
            futs.append(ex.submit(run, tune, "tune", "preprocessing hyper-parameter tuning", log("tune")))
        futs.append(ex.submit(lambda: [run(c, n, d, log(n)) for n, d, c in side]))
        for fu in futs:
            fu.result()

    # ---- stage 2
    tasks = []                                     # (name, description, command); longest first for better packing
    for s in sd:
        tasks.append((f"feature_kalman_s{s}", f"seed {s}: Kalman on CNN features, 11 variants x 13 conditions",
                      [py, "-m", "experiments.run_feature_kalman", "--out-dir", out, "--seeds", s] + q + f))
        if not args.skip_extras:
            tasks.append((f"noiseaware_s{s}", f"seed {s}: corruption-aware training of 6 variants",
                          [py, "-m", "experiments.run_noiseaware", "--out-dir", out, "--seeds", s] + q + f))
        tasks.append((f"grid_s{s}", f"seed {s}: main grid, 5 preprocessing x 3 models x 13 conditions",
                      [py, "-m", "experiments.run_grid", "--out-dir", out, "--seeds", s] + q + f))
    banner(f"STAGE 2/4: main experiments ({len(tasks)} per-seed tasks over {args.jobs} workers)",
           "grid          : 5 preprocessing x 3 models x 13 conditions (75 model trainings per seed set)\n"
           "feature_kalman: Kalman filtering of CNN features before/after pooling (plug-in and end-to-end)\n"
           "noiseaware    : same variants trained on corrupted data, with a matched baseline\n"
           "Per-epoch progress lines show: epoch, validation accuracy, best so far @ epoch.")
    DONE["total"] += len(tasks)
    with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for fu in [ex.submit(run, cmd, name, desc, log(name)) for name, desc, cmd in tasks]:
            fu.result()

    # ---- stage 3
    banner("STAGE 3/4: analysis", "Aggregate seeds, bootstrap CIs over subjects, paired tests, figures, LaTeX tables, summary.")
    analyses = ["analyze_grid", "analyze_feature_kalman", "analyze_control", "analyze_literature"]
    if not args.skip_extras:
        analyses.append("analyze_noiseaware")
    DONE["total"] += len(analyses) + 1
    for mod in analyses + ["summary"]:             # summary last: it reads every other table
        run([py, "-m", f"analysis.{mod}", "--results-dir", out], mod, f"analysis step {mod}", log(f"analysis_{mod}"))

    # ---- stage 4
    banner("STAGE 4/4: bundle", "Zip CSVs, figures, tables, logs and environment info (no models, no data).")
    bundle(out, os.path.join(ROOT, args.zip))
    stop.set()
    banner(f"ALL DONE in {fmt(time.time() - T0)}", f"Download: {os.path.join(ROOT, args.zip)}")


if __name__ == "__main__":
    main()
