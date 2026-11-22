#!/usr/bin/env python3
"""Run the whole study in one go and bundle the results into a single zip.

    python run_all.py                  # full study: 4 datasets, small networks
    python run_all.py --quick          # smoke test of every stage (minutes)
    python run_all.py --datasets uci_har --seeds 0 1 2

Datasets: UCI-HAR (primary, 5 seeds), MotionSense, WISDM, PAMAP2 (3 seeds). Results go to <out-dir>/<dataset>/.
Stages (each resumable: finished per-seed outputs are skipped unless --force):
  0  download the datasets
  1  tune preprocessing per dataset (validation subjects only)
  2  main grid, feature-space Kalman, controls, noise-aware training, best-pipeline search, literature final-fit (UCI-HAR)
  3  per-dataset analyses + cross-dataset summary (criteria table, hypotheses H1-H4)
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


def run(cmd, name, desc, log_path, env=None):
    """Run `cmd`, streaming every output line live with a [name] prefix; also saved to log_path."""
    t0 = time.time()
    RUNNING[name] = {"start": t0, "last": "starting ..."}
    say(f"{stamp()} >> START  [{name}] {desc}")
    with open(log_path, "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, env={**os.environ, **(env or {})})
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
    ap.add_argument("--datasets", nargs="+", default=["uci_har", "motionsense", "wisdm", "pamap2"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="seeds for UCI-HAR (primary dataset)")
    ap.add_argument("--seeds-other", type=int, nargs="+", default=[0, 1, 2], help="seeds for the other datasets")
    ap.add_argument("--size", choices=["small", "full"], default="small", help="small (15-50K params) or the original models")
    ap.add_argument("--jobs", type=int, default=2, help="parallel workers on the one GPU (Colab has 2 CPU cores)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 1-3 epochs, reduced conditions")
    ap.add_argument("--skip-tune", action="store_true", help="use configs/tuned_params.json instead of re-tuning")
    ap.add_argument("--skip-extras", action="store_true", help="skip noise-aware training")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="only task start/finish lines and heartbeats")
    ap.add_argument("--zip", default="results_bundle.zip")
    args = ap.parse_args()
    QUIET = args.quiet
    out = os.path.join(ROOT, args.out_dir)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    py = sys.executable
    f = ["--force"] if args.force else []
    log = lambda name: os.path.join(out, "logs", f"{name}.log")
    seeds_of = lambda d: [0] if args.quick else (args.seeds if d == "uci_har" else args.seeds_other)
    q = ["--quick", "--epochs", "2"] if args.quick else []
    dout = lambda d: os.path.join(out, d)
    denv = lambda d: {"KALMANHAR_DATASET": d, "KALMANHAR_SIZE": args.size}
    for d in args.datasets:
        os.makedirs(os.path.join(dout(d), "logs"), exist_ok=True)

    banner("STUDY: Kalman filtering for robust wearable activity recognition (4 datasets)",
           f"mode={'QUICK smoke test' if args.quick else 'FULL'}  datasets={args.datasets}  networks={args.size}  "
           f"parallel workers={args.jobs}  results dir={out}")
    for line in environment(out):
        say("  " + line)
    say("  (output lines below are prefixed with the task that printed them; a heartbeat appears every minute)")

    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()

    # ---- stage 0
    banner("STAGE 0/4: datasets", "Download UCI-HAR, MotionSense, WISDM, PAMAP2 and verify them (PAMAP2 is ~700 MB).")
    DONE["total"] += 1
    run([py, "scripts/download_data.py", "--dest", os.path.join(ROOT, "data"), "--datasets", *args.datasets],
        "download", "download + verify datasets", log("download"))

    # ---- stage 1
    banner("STAGE 1/4: tuning (per dataset, validation subjects only)",
           "Choose Butterworth cutoff, Kalman Q/R/gate, wavelet level with a small CNN per candidate.")
    tune_tasks = []
    for d in args.datasets:
        if args.skip_tune:
            continue
        cmd = [py, "-m", "experiments.tune_preprocess", "--out-dir", dout(d)] + (["--epochs", "2", "--only", "butterworth"] if args.quick else [])
        tune_tasks.append((f"{d}_tune", f"{d}: preprocessing hyper-parameter tuning", cmd, d))
    DONE["total"] += len(tune_tasks)
    with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for fu in [ex.submit(run, c, n, desc, log(n), denv(d)) for n, desc, c, d in tune_tasks]:
            fu.result()

    # ---- stage 2
    tasks = []                                     # (name, description, command, dataset)
    for d in args.datasets:
        sd = [str(s) for s in seeds_of(d)]
        for s in sd:
            base = ["--out-dir", dout(d), "--seeds", s]
            tasks.append((f"{d}_best_s{s}", f"{d} seed {s}: best-pipeline search (3 backbones x Kalman/non-Kalman x clean/aug)",
                          [py, "-m", "experiments.run_best"] + base + q + f, d))
            tasks.append((f"{d}_feature_kalman_s{s}", f"{d} seed {s}: Kalman on CNN features, 11 variants x 13 conditions",
                          [py, "-m", "experiments.run_feature_kalman"] + base + q + f, d))
            if not args.skip_extras:
                tasks.append((f"{d}_noiseaware_s{s}", f"{d} seed {s}: corruption-aware training of 6 variants",
                              [py, "-m", "experiments.run_noiseaware"] + base + q + f, d))
            tasks.append((f"{d}_control_s{s}", f"{d} seed {s}: training-free smoothing controls",
                          [py, "-m", "experiments.run_control"] + base + q + f, d))
            tasks.append((f"{d}_grid_s{s}", f"{d} seed {s}: main grid, 5 preprocessing x 3 models x 13 conditions",
                          [py, "-m", "experiments.run_grid"] + base + q + f, d))
            if d == "uci_har":
                tasks.append((f"{d}_literature_s{s}", f"{d} seed {s}: final fit on all 21 training subjects + SVM (literature comparison)",
                              [py, "-m", "experiments.run_literature"] + base + f + (["--skip-svm"] if args.quick else []), d))
    banner(f"STAGE 2/4: main experiments ({len(tasks)} per-seed tasks over {args.jobs} workers)",
           "grid          : 5 preprocessing x 3 models x 13 conditions\n"
           "feature_kalman: Kalman filtering of CNN features before/after pooling (plug-in and end-to-end)\n"
           "control       : training-free smoothing of the same network (EMA / moving average)\n"
           "noiseaware    : the same variants trained on corrupted data, with a matched baseline\n"
           "best          : search for the best pipeline (backbones x Kalman/HMM/EMA stages x clean/aug training)\n"
           "Per-epoch progress lines show: epoch, validation accuracy, best so far @ epoch.")
    DONE["total"] += len(tasks)
    with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for fu in [ex.submit(run, cmd, name, desc, log(name), denv(d)) for name, desc, cmd, d in tasks]:
            fu.result()

    # ---- stage 3
    banner("STAGE 3/4: analysis", "Per dataset: aggregate seeds, bootstrap CIs over subjects, paired tests, figures, tables; then a cross-dataset summary.")
    steps = []
    for d in args.datasets:
        mods = ["analyze_grid", "analyze_feature_kalman", "analyze_control", "analyze_best"]
        if d == "uci_har":
            mods.append("analyze_literature")
        if not args.skip_extras:
            mods.append("analyze_noiseaware")
        for mod in mods:
            steps.append((f"{d}_{mod}", [py, "-m", f"analysis.{mod}", "--results-dir", dout(d)], d))
        steps.append((f"{d}_summary", [py, "-m", "analysis.summary", "--results-dir", dout(d)], d))
    steps.append(("cross_dataset", [py, "-m", "analysis.cross_dataset", "--results-root", out], None))
    DONE["total"] += len(steps)
    for name, cmd, d in steps:
        run(cmd, name, f"analysis step {name}", log(f"analysis_{name}"), denv(d) if d else None)

    # ---- stage 4
    banner("STAGE 4/4: bundle", "Zip CSVs, figures, tables, logs and environment info (no models, no data).")
    bundle(out, os.path.join(ROOT, args.zip))
    stop.set()
    banner(f"ALL DONE in {fmt(time.time() - T0)}", f"Download: {os.path.join(ROOT, args.zip)}")


if __name__ == "__main__":
    main()
