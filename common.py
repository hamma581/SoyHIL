"""Shared helpers: data loading from split CSVs, metrics, timing.

Every script reads the split CSVs written by 01_prepare_splits.py, so all
models (proposed, ablations, baselines, incremental) see EXACTLY the same
train / val / test images.
"""
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

IMG_SIZE = 128
AUTOTUNE = tf.data.AUTOTUNE


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_split(split_dir: str, dataset: str):
    """Return dict split -> DataFrame(path, label, label_id) and class list."""
    import config
    out = {}
    for s in ("train", "val", "test"):
        df = pd.read_csv(os.path.join(split_dir, f"{dataset}_{s}.csv"))
        df["path"] = [_local_path(p, config.CACHE_DIR) for p in df["path"]]
        out[s] = df
    with open(os.path.join(split_dir, f"{dataset}_classes.json")) as f:
        classes = json.load(f)
    return out, classes


def _local_path(p, cache_dir):
    """Split files written on Windows (<drive>\\...\\cache\\SLD\\...) also work on Kaggle/Linux."""
    if os.path.exists(p):
        return p
    parts = re.split(r"(?:^|[\\/])cache[\\/]", p, maxsplit=1)
    if len(parts) == 2:  # works for "<drive>\\...\\cache\\SLD\\..." and for "cache/SLD/..."
        q = os.path.join(str(cache_dir), *re.split(r"[\\/]", parts[1]))
        if os.path.exists(q):
            return q
    raise FileNotFoundError(f"image not found: {p}  (is the cache/ folder next to the code?)")


def _decode(path, size):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (size, size))
    return tf.cast(img, tf.float32) / 255.0


# Augmentation is applied ONLY to training batches, on the fly.
# Never augment before splitting and never augment val/test.
_augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
], name="train_aug")


def make_ds(df, n_classes, batch=16, train=False, size=IMG_SIZE, label_offset=0):
    paths = df["path"].values
    labels = df["label_id"].values + label_offset
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if train:
        ds = ds.shuffle(len(df), reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (_decode(p, size), tf.one_hot(y, n_classes)),
                num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch)
    if train:
        ds = ds.map(lambda x, y: (_augment(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def class_weights(df, n_classes):
    counts = np.bincount(df["label_id"].values, minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return {i: float(w[i]) for i in range(n_classes)}


def evaluate(model, ds, class_names):
    y_true, y_prob = [], []
    for x, y in ds:
        y_prob.append(model.predict_on_batch(x))
        y_true.append(np.argmax(y.numpy(), 1))
    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)
    y_pred = y_prob.argmax(1)
    p, r, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(sup[i])}
                      for i, c in enumerate(class_names)},
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=range(len(class_names))).tolist(),
        "n_test": int(len(y_true)),
    }, y_true, y_prob


def inference_ms(model, size=IMG_SIZE, n=200):
    """Mean latency of ONE image (batch 1) through a compiled graph, after warm-up.
    Eager calls add Python overhead that differs between models, so tf.function is used."""
    x = tf.random.uniform((1, size, size, 3))
    fn = tf.function(lambda z: model(z, training=False))
    for _ in range(20):
        fn(x).numpy()
    t = time.perf_counter()
    for _ in range(n):
        fn(x).numpy()
    return (time.perf_counter() - t) / n * 1000.0


def mean_std(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1) if len(a) > 1 else 0.0)
