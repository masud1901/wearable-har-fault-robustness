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
  3  per-dataset analyses + cross-dataset summary (criteria table, hypotheses H1-H4; wording in README section Hypotheses)
  4  results_bundle.zip  (CSV / figures / tables / logs / environment; no models, no data)

Everything is streamed live: each output line is prefixed with the task name, a heartbeat every
minute shows what is running, and progress/ETA are printed as tasks finish. Full logs: <out-dir>/logs/.

Cloud/CI use (e.g. Kaggle): ``--data-dir`` keeps datasets outside the repo, ``--stage`` runs a
single part of the pipeline, and ``--time-budget-min`` stops starting new tasks when the budget is
nearly spent. Analysis and the bundle still run on whatever finished, so a time-limited kernel
always commits usable output.
"""
import argparse
import concurrent.futures as cf
import glob
import os
import re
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
DEADLINE = None       # absolute time after which no new task is started (None = no limit)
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


def run_tasks(tasks, jobs, log_fn, env_fn, reserve=0.0, label="task", continue_on_error=False):
    """Run (name, desc, cmd, dataset) tasks with at most `jobs` in flight.

    Stops starting new tasks when fewer than `reserve` seconds remain in the time budget. On failure
    it either stops the remaining tasks or (with continue_on_error) carries on with the rest.
    Returns the failed names.
    """
    pending = list(tasks)
    running = {}
    failed = []
    stop_new = False
    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        while pending or running:
            while pending and len(running) < max(1, jobs) and not stop_new:
                if DEADLINE is not None and DEADLINE - time.time() <= reserve:
                    say(f"{stamp()} -- TIME BUDGET reached: not starting {len(pending)} remaining {label}(s); "
                        f"keeping {fmt(max(0.0, DEADLINE - time.time()))} for analysis and the bundle")
                    for n, _, _, _ in pending:
                        say(f"{stamp()} -- SKIP   [{n}]")
                    pending.clear()
                    stop_new = True
                    break
                name, desc, cmd, d = pending.pop(0)
                running[ex.submit(run, cmd, name, desc, log_fn(name), env_fn(d))] = name
            if not running:
                break
            done, _ = cf.wait(list(running), return_when=cf.FIRST_COMPLETED)
            for fut in done:
                name = running.pop(fut)
                try:
                    fut.result()
                except Exception as exc:                       # noqa: BLE001 - report and continue
                    failed.append(name)
                    say(f"{stamp()} !! task [{name}] failed: {exc}")
                    if not continue_on_error:
                        stop_new = True
            if stop_new and pending:
                for n, _, _, _ in pending:
                    say(f"{stamp()} -- SKIP   [{n}] (stopped after an earlier failure)")
                pending.clear()
    return failed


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
        if DEADLINE is not None:
            lines.append(f"       time budget: {fmt(max(0.0, DEADLINE - time.time()))} left")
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
    global QUIET, DEADLINE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--datasets", nargs="+", default=["uci_har", "motionsense", "wisdm", "pamap2"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="seeds for UCI-HAR (primary dataset)")
    ap.add_argument("--seeds-other", type=int, nargs="+", default=[0, 1, 2], help="seeds for the other datasets")
    ap.add_argument("--size", choices=["small", "full"], default="small", help="small (15-25K params) or the original models")
    ap.add_argument("--jobs", type=int, default=2, help="parallel workers on the one GPU (Colab has 2 CPU cores)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, 1-3 epochs, reduced conditions")
    ap.add_argument("--skip-tune", action="store_true", help="reuse results/<dataset>/tuned_params.json (or the UCI fallback) instead of re-tuning")
    ap.add_argument("--skip-extras", action="store_true", help="skip noise-aware training")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="only task start/finish lines and heartbeats")
    ap.add_argument("--zip", default="results_bundle.zip", help="bundle path (absolute or relative to the repo)")
    ap.add_argument("--no-bundle", action="store_true", help="do not write the results zip")
    ap.add_argument("--data-dir", default=None, help="dataset root (default: <repo>/data); also sets KALMANHAR_DATA_DIR")
    ap.add_argument("--stage", choices=["all", "download", "tune", "experiments", "analysis", "bundle"],
                    default="all", help="run one part of the pipeline (default: all)")
    ap.add_argument("--time-budget-min", type=float, default=0.0,
                    help="stop starting new tasks after this many minutes; analysis and the bundle still run "
                         "on whatever finished (0 = no limit, for cloud kernels with a wall-clock cap)")
    ap.add_argument("--skip-cross", action="store_true",
                    help="skip the cross-dataset summary (useful when several processes share one output root)")
    ap.add_argument("--only", nargs="+", default=None,
                    choices=["grid", "feature_kalman", "control", "noiseaware", "best", "literature", "heldout", "combo"],
                    help="run only these experiment families (default: all; heldout runs only when listed here "
                         "or when --with-heldout is given)")
    ap.add_argument("--preps", nargs="+", default=None,
                    help="run the grid on these preprocessing steps only, and re-tune just those (e.g. after a filter fix)")
    ap.add_argument("--with-heldout", action="store_true", help="add the held-out corruption experiment to a full run")
    ap.add_argument("--continue-on-error", action="store_true",
                    help="keep going when a task fails (default: finish and exit non-zero)")
    args = ap.parse_args()
    QUIET = args.quiet
    DEADLINE = T0 + args.time_budget_min * 60.0 if args.time_budget_min and args.time_budget_min > 0 else None

    out = os.path.join(ROOT, args.out_dir)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    py = sys.executable
    f = ["--force"] if args.force else []
    log = lambda name: os.path.join(out, "logs", f"{name}.log")
    seeds_of = lambda d: [0] if args.quick else (args.seeds if d == "uci_har" else args.seeds_other)
    q = ["--quick", "--epochs", "2"] if args.quick else []
    dout = lambda d: os.path.join(out, d)
    data_dir = args.data_dir or os.path.join(ROOT, "data")
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(ROOT, data_dir)
    os.makedirs(data_dir, exist_ok=True)
    denv = lambda d: {"KALMANHAR_DATASET": d, "KALMANHAR_SIZE": args.size,
                      "KALMANHAR_DATA_DIR": data_dir,
                      "KALMANHAR_DATA": os.path.join(data_dir, "UCI HAR Dataset")}
    for d in args.datasets:
        os.makedirs(os.path.join(dout(d), "logs"), exist_ok=True)
    zip_path = None if args.no_bundle else (args.zip if os.path.isabs(args.zip) else os.path.join(ROOT, args.zip))

    do_download = args.stage in ("all", "download")
    do_tune = args.stage in ("all", "tune") and not args.skip_tune
    do_exp = args.stage in ("all", "experiments")
    do_analysis = args.stage in ("all", "analysis")

    banner("STUDY: Kalman filtering for robust wearable activity recognition (4 datasets)",
           f"mode={'QUICK smoke test' if args.quick else 'FULL'}  datasets={args.datasets}  networks={args.size}  "
           f"stage={args.stage}  parallel workers={args.jobs}  results dir={out}  data dir={data_dir}"
           + (f"  time budget={args.time_budget_min:.0f} min" if DEADLINE else ""))
    for line in environment(out):
        say("  " + line)
    say("  (output lines below are prefixed with the task that printed them; a heartbeat appears every minute)")

    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    failures = []

    # ---- stage 0
    if do_download:
        banner("STAGE 0/4: datasets", "Download UCI-HAR, MotionSense, WISDM, PAMAP2 and verify them (PAMAP2 is ~700 MB).")
        DONE["total"] += 1
        try:
            run([py, "scripts/download_data.py", "--dest", data_dir, "--datasets", *args.datasets],
                "download", "download + verify datasets", log("download"))
        except Exception as exc:                            # noqa: BLE001 - a retry may fix the download
            failures.append("download")
            say(f"{stamp()} !! download failed: {exc}")
            if not args.continue_on_error:
                stop.set()
                raise

    # ---- stage 1
    tune_tasks = []
    for d in args.datasets if do_tune else []:
        cmd = [py, "-m", "experiments.tune_preprocess", "--out-dir", dout(d)] + (["--epochs", "2", "--only", "butterworth"] if args.quick else [])
        if args.preps and not args.quick:
            tunable = [p for p in args.preps if p != "none"]
            if not tunable:
                continue
            cmd += ["--only", *tunable, "--retune"]
        tune_tasks.append((f"{d}_tune", f"{d}: preprocessing hyper-parameter tuning", cmd, d))
    if tune_tasks:
        banner("STAGE 1/4: tuning (per dataset, validation subjects only)",
               "Choose Butterworth cutoff, Kalman Q/R/gate, wavelet level with a small CNN per candidate.")
        DONE["total"] += len(tune_tasks)
        failures += run_tasks(tune_tasks, args.jobs, log, denv, reserve=900, label="tuning task",
                              continue_on_error=args.continue_on_error)

    # ---- stage 2
    tasks = []                                     # (name, description, command, dataset)
    if do_exp:
        for d in args.datasets:
            sd = [str(s) for s in seeds_of(d)]
            if d == "uci_har" and not args.quick:
                tasks.append((f"{d}_lit_svm", f"{d}: RBF SVM benchmark on the 561 official features",
                              [py, "-m", "experiments.run_literature", "--out-dir", dout(d), "--svm-only"] + f, d))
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
                              [py, "-m", "experiments.run_grid"] + base + q + f + (["--preps", *args.preps] if args.preps else []), d))
                tasks.append((f"{d}_heldout_s{s}", f"{d} seed {s}: held-out corruption (train on 3 types, test on the 4th)",
                              [py, "-m", "experiments.run_heldout"] + base + q + f, d))
                tasks.append((f"{d}_combo_s{s}", f"{d} seed {s}: held-out corruption, augmentation + matched filter front end",
                              [py, "-m", "experiments.run_heldout", "--combo"] + base + q + f, d))
                if d == "uci_har":
                    tasks.append((f"{d}_literature_s{s}", f"{d} seed {s}: final fit on all 21 training subjects (SVM is a separate task)",
                                  [py, "-m", "experiments.run_literature"] + base + f + ["--skip-svm"], d))
    def family(name, d):
        fam = re.sub(r"_s\d+$", "", name[len(d) + 1:])
        return "literature" if fam == "lit_svm" else fam

    wanted = set(args.only) if args.only else {"grid", "feature_kalman", "control", "noiseaware", "best", "literature"} | (
        {"heldout"} if args.with_heldout else set())
    tasks = [t for t in tasks if family(t[0], t[3]) in wanted]
    if tasks:
        banner(f"STAGE 2/4: main experiments ({len(tasks)} per-seed tasks over {args.jobs} workers)",
               "grid          : 5 preprocessing x 3 models x 13 conditions\n"
               "feature_kalman: Kalman filtering of CNN features before/after pooling (plug-in and end-to-end)\n"
               "control       : training-free smoothing of the same network (EMA / moving average)\n"
               "noiseaware    : the same variants trained on corrupted data, with a matched baseline\n"
               "heldout       : augmentation with 3 corruption types, tested on the unseen 4th\n"
               "best          : search for the best pipeline (backbones x Kalman/HMM/EMA stages x clean/aug training)\n"
               "Per-epoch progress lines show: epoch, validation accuracy, best so far @ epoch.")
        DONE["total"] += len(tasks)
        failures += run_tasks(tasks, args.jobs, log, denv, reserve=900, label="experiment",
                              continue_on_error=args.continue_on_error)

    # ---- stage 3
    def has(results_dir, pattern):
        return bool(glob.glob(os.path.join(results_dir, pattern)))

    if do_analysis:
        banner("STAGE 3/4: analysis", "Per dataset: aggregate seeds, bootstrap CIs over subjects, paired tests, figures, tables; then a cross-dataset summary.")
        steps = []
        for d in args.datasets:
            rd = dout(d)
            fk_ok = has(rd, "fk_seed*_subject.csv")
            mods = []
            if has(rd, "grid_seed*_subject.csv"):
                mods.append("analyze_grid")
            if fk_ok:
                mods.append("analyze_feature_kalman")
            if fk_ok and has(rd, "ctrl_seed*_subject.csv"):
                mods.append("analyze_control")
            if has(rd, "best_seed*_subject.csv"):
                mods.append("analyze_best")
            if d == "uci_har" and (has(rd, "lit_seed*_models.csv") or has(rd, "lit_svm561.json")):
                mods.append("analyze_literature")
            if fk_ok and not args.skip_extras and has(rd, "na_seed*_subject.csv"):
                mods.append("analyze_noiseaware")
            if has(rd, "ho_seed*_subject.csv"):
                mods.append("analyze_heldout")
            if has(rd, "hc_seed*_subject.csv"):
                mods.append("analyze_combo")
            for mod in mods:
                steps.append((f"{d}_{mod}", [py, "-m", f"analysis.{mod}", "--results-dir", rd], d))
            if has(rd, "grid_seed*_subject.csv"):
                steps.append((f"{d}_summary", [py, "-m", "analysis.summary", "--results-dir", rd], d))
        if not args.skip_cross and not args.only:
            steps.append(("cross_dataset", [py, "-m", "analysis.cross_dataset", "--results-root", out], None))
        DONE["total"] += len(steps)
        for name, cmd, d in steps:
            try:
                run(cmd, name, f"analysis step {name}", log(f"analysis_{name}"), denv(d) if d else None)
            except Exception as exc:                        # noqa: BLE001 - keep the other analyses going
                failures.append(name)
                say(f"{stamp()} !! analysis [{name}] failed: {exc}")

    # ---- stage 4
    if zip_path:
        banner("STAGE 4/4: bundle", "Zip CSVs, figures, tables, logs and environment info (no models, no data).")
        try:
            bundle(out, zip_path)
        except Exception as exc:                            # noqa: BLE001
            failures.append("bundle")
            say(f"{stamp()} !! bundle failed: {exc}")
    stop.set()
    if failures:
        say(f"{stamp()} FINISHED WITH {len(failures)} FAILURE(S): {', '.join(failures)}")
    banner(f"ALL DONE in {fmt(time.time() - T0)}",
           (f"Download: {zip_path}" if zip_path else "No bundle requested")
           + (f"   failures: {len(failures)}" if failures else ""))
    if failures and not args.continue_on_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
