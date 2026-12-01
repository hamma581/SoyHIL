"""ONE-CLICK RUN for all classification + incremental experiments.

    python run_all.py --quick              # short smoke test (numbers NOT for the paper)
    python run_all.py                      # everything
    python run_all.py --part main          # proposed model, 5 seeds, 3 datasets
    python run_all.py --part ablation      # 5 ablation variants on SLD + SSC
    python run_all.py --part incremental   # fine-tune / joint / replay (M, lambda)
    python run_all.py --part baselines     # 5 ImageNet CNNs (needs a GPU -> Kaggle)

Finished experiments are skipped, so after a crash / 12-h Kaggle limit just run it again.
Detection (YOLO) is separate: 04_detection.py.
"""
import argparse
import os
import subprocess
import sys
import time

import config

config.go_to_project()
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--part", default="all",
                choices=["all", "main", "ablation", "incremental", "baselines", "cv", "leak", "tables"])
ap.add_argument("--arch", default="EfficientNetB0",
                help="proposed model used for main / ablation / incremental "
                     "(hybrid_v1 = old paper model, hybrid_v2, hybrid_v3)")
ap.add_argument("--datasets", nargs="+", default=None,
                help="limit main/baselines to some datasets, e.g. --datasets SLD")
ap.add_argument("--inc_set", default="all", choices=["all", "core", "memory", "lambda", "reg"],
                help="which incremental experiments to run (split to stay under 12 h)")
ap.add_argument("--cv_archs", nargs="+", default=None,
                help="models for --part cv, e.g. EfficientNetB0 hybrid_v4 ResNet50")
a = ap.parse_args()
DSETS = a.datasets or list(config.DATASETS)

PY = sys.executable
Q = ["--seeds", "0", "--epochs", "1"] if a.quick else []
if a.quick:
    os.environ["SOY_QUICK"] = "1"          # children write into _quick_test/
    print(">>> QUICK MODE: output goes to _quick_test/. It only tests that everything runs.")


def run(args, done_file=None):
    if done_file and os.path.exists(done_file):
        print("skip (done):", done_file)
        return
    print("\n" + "=" * 80 + "\n>>>", " ".join(args), "\n" + "=" * 80, flush=True)
    t = time.time()
    r = subprocess.run([PY, str(config.PROJECT_DIR / args[0])] + args[1:])
    if r.returncode != 0:
        sys.exit(f"FAILED: {' '.join(args)}")
    print(f"finished in {(time.time() - t) / 60:.1f} min", flush=True)


def done(path):
    return None if a.quick else path


def want(part):
    return a.part in ("all", part)


if not all(os.path.exists(config.SPLITS_DIR / f"{n}_test.csv") for n in config.DATASETS):
    sys.exit("splits/ missing: run 01_prepare_splits.py first.")

if want("main"):
    for D in DSETS:
        run(["02_train_classifier.py", "--dataset", D, "--arch", a.arch] + Q,
            done(f"results/{D}/{a.arch}_full.json"))

if want("ablation"):
    for D in ["SLD", "SSC"]:
        for V in (config.ABLATIONS[:1] if a.quick else config.ABLATIONS):
            run(["02_train_classifier.py", "--dataset", D, "--arch", a.arch, "--variant", V] + Q,
                done(f"results/{D}/{a.arch}_{V}.json"))

if want("incremental"):
    # split into sets so that no single Kaggle run passes the 12-h limit:
    #   core   = fine-tune, joint, replay M=500        (main table)
    #   memory = replay M=100, 200, 1000               (buffer-size sensitivity)
    #   lambda = replay M=500, lambda 0.5 and 2.0      (loss-weight sensitivity)
    QI = (["--seeds", "0", "--epochs", "1"] if a.quick else []) + ["--arch", a.arch]
    jobs = []
    if a.inc_set in ("all", "core"):
        jobs += [("finetune", None, None), ("joint", None, None), ("replay", 500, "1.0")]
    if a.inc_set in ("all", "memory") and not a.quick:
        jobs += [("replay", m, "1.0") for m in (100, 200, 1000)]
    if a.inc_set in ("all", "lambda") and not a.quick:
        jobs += [("replay", 500, l) for l in ("0.5", "2.0")]
    if a.inc_set in ("all", "reg"):          # exemplar-free baselines (no stored images)
        jobs += [("lwf", None, None), ("ewc", None, None)]
    for strat, M, L in jobs:
        if strat == "replay":
            run(["03_incremental.py", "--strategy", "replay", "--memory", str(M), "--lam", L] + QI,
                done(f"results/incremental/replay_{a.arch}_M{M}_lam{L}.json"))
        elif strat == "lwf":
            run(["03_incremental.py", "--strategy", "lwf", "--alpha", "1.0"] + QI,
                done(f"results/incremental/lwf_{a.arch}_a1.0.json"))
        elif strat == "ewc":
            run(["03_incremental.py", "--strategy", "ewc", "--ewc_lam", "5000"] + QI,
                done(f"results/incremental/ewc_{a.arch}_l5000.json"))
        else:
            run(["03_incremental.py", "--strategy", strat] + QI,
                done(f"results/incremental/{strat}_{a.arch}.json"))

if want("baselines") and not a.quick:      # far too slow on a CPU for a quick test
    seeds = ["--seeds"] + [str(s) for s in config.BASELINE_SEEDS]
    for D in DSETS:
        for B in config.BASELINES:
            run(["02_train_classifier.py", "--dataset", D, "--arch", B] + seeds,
                done(f"results/{D}/{B}_full.json"))

if a.part == "cv":                         # SLDD: 5-fold group cross-validation
    run(["08_make_cv_folds.py", "--dataset", "SLDD", "--k", "5"])
    for arch in (a.cv_archs or [a.arch]):
        for k in range(5):
            D = f"SLDD_f{k}"
            run(["02_train_classifier.py", "--dataset", D, "--arch", arch, "--seeds", "0"] + Q[2:],
                done(f"results/{D}/{arch}_full.json"))

if a.part == "leak":                       # same model, RANDOM image-level split (leaky)
    seeds = ["--seeds"] + [str(s) for s in config.BASELINE_SEEDS]
    for D in (a.datasets or ["SLD", "SSC"]):
        if D == "SLDD":                    # SLDD: random 5-fold, compare with group 5-fold CV
            run(["09_random_split.py", "--dataset", "SLDD", "--k", "5"])
            for k in range(5):
                run(["02_train_classifier.py", "--dataset", f"SLDD_rf{k}", "--arch", a.arch, "--seeds", "0"],
                    done(f"results/SLDD_rf{k}/{a.arch}_full.json"))
        else:
            run(["09_random_split.py", "--dataset", D])
            run(["02_train_classifier.py", "--dataset", f"{D}_rand", "--arch", a.arch] + seeds,
                done(f"results/{D}_rand/{a.arch}_full.json"))

run(["05_make_figures_tables.py"])
print("\nDONE (part = %s). Open tables.md and figures/ ." % a.part +
      (" QUICK test only - numbers are not for the paper." if a.quick else ""))
