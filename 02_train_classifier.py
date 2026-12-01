"""Train/evaluate one architecture on one dataset over several seeds.

Fills: Table VII-IX (per-class results), Table X (same-split baselines),
Table XII (classifier ablation), and the mean +/- std in the abstract.

Examples
  # proposed model, 5 seeds
  python 02_train_classifier.py --dataset SLD --arch hybrid_v1 --seeds 0 1 2 3 4
  # ablation
  for v in no_attention no_residual no_layernorm cnn_only attention_only; do
      python 02_train_classifier.py --dataset SLD --arch hybrid_v1 --variant $v
  done
  # baselines on the SAME split
  for b in ResNet50 DenseNet121 MobileNetV2 EfficientNetB0 ConvNeXtTiny; do
      python 02_train_classifier.py --dataset SLD --arch $b
  done
Results -> results/<dataset>/<arch>_<variant>.json  (summary + every seed)
"""
import argparse
import json
import os

import numpy as np
import tensorflow as tf

from common import (class_weights, evaluate, inference_ms, load_split, make_ds,
                    mean_std, set_seed)
from models import build
import config


def run_one(args, seed, splits, classes):
    set_seed(seed)
    n = len(classes)
    tr = make_ds(splits["train"], n, args.batch, train=True)
    va = make_ds(splits["val"], n, args.batch)
    te = make_ds(splits["test"], n, args.batch)
    model = build(args.arch, n, args.variant)
    lr = args.lr if args.arch.startswith("hybrid") else args.lr_baseline
    model.compile(tf.keras.optimizers.Adam(lr),
                  tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                  metrics=["accuracy"])
    ckpt = f"ckpt/{args.dataset}_{args.arch}_{args.variant}_s{seed}.weights.h5"
    os.makedirs("ckpt", exist_ok=True)
    cbs = [tf.keras.callbacks.EarlyStopping("val_loss", patience=args.patience,
                                            restore_best_weights=True),
           tf.keras.callbacks.ModelCheckpoint(ckpt, "val_loss", save_best_only=True,
                                              save_weights_only=True),
           tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=4)]
    hist = model.fit(tr, validation_data=va, epochs=args.epochs,
                     class_weight=class_weights(splits["train"], n),
                     callbacks=cbs, verbose=2)
    val_res, _, _ = evaluate(model, va, classes)            # for model selection
    res, y_true, y_prob = evaluate(model, te, classes)       # TEST set, reported only
    res.update(seed=seed, epochs_run=len(hist.history["loss"]),
               history={k: [float(v) for v in vals] for k, vals in hist.history.items()},
               val_accuracy=val_res["accuracy"], val_macro_f1=val_res["macro_f1"],
               params=int(model.count_params()),
               inference_ms=inference_ms(model))
    np.savez(f"results/{args.dataset}/{args.arch}_{args.variant}_s{seed}_pred.npz",
             y_true=y_true, y_prob=y_prob, classes=np.array(classes))
    return res


def main():
    config.go_to_project()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="SLD",
                    help="SLD, SSC, SLDD or a CV fold such as SLDD_f0")
    ap.add_argument("--arch", default="hybrid_v1")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--splits", default=str(config.SPLITS_DIR))
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_baseline", type=float, default=1e-4)
    args = ap.parse_args()
    os.makedirs(f"results/{args.dataset}", exist_ok=True)
    splits, classes = load_split(args.splits, args.dataset)
    runs = []
    for s in args.seeds:
        # every finished seed is saved at once, so a stopped run (laptop off,
        # Kaggle 12-h limit) continues from the next seed instead of from zero
        seed_file = f"results/{args.dataset}/seeds/{args.arch}_{args.variant}_s{s}.json"
        if os.path.exists(seed_file):
            print(f"seed {s}: already done, loading {seed_file}")
            runs.append(json.load(open(seed_file)))
            continue
        r = run_one(args, s, splits, classes)
        os.makedirs(os.path.dirname(seed_file), exist_ok=True)
        json.dump(r, open(seed_file, "w"), default=float)
        runs.append(r)
    summary = {k: mean_std([r[k] for r in runs])
               for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "kappa",
                         "inference_ms", "val_accuracy", "val_macro_f1") if k in runs[0]}
    summary["params"] = runs[0]["params"]
    summary["n_test"] = runs[0]["n_test"]
    out = {"dataset": args.dataset, "arch": args.arch, "variant": args.variant,
           "classes": classes, "summary_mean_std": summary, "runs": runs}
    path = f"results/{args.dataset}/{args.arch}_{args.variant}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("\n=== SUMMARY (mean, std over seeds) ===")
    for k, v in summary.items():
        print(f"{k:16s} {v}")
    print("saved", path)


if __name__ == "__main__":
    main()
