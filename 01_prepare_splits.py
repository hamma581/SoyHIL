"""STEP 1: leakage-free train/val/test splits for SLD, SSC and SLDD.

Just press Run. Paths come from config.py.

What it does for each dataset:
  1. Reads ONLY the original class folders (excluded folders from config.py are skipped).
  2. Saves a small resized copy of every image in cache/ (your originals are never changed).
     SLDD photos are ~4000 px / 2-3 MB; resizing once makes training ~20x faster.
  3. Groups near-duplicates so they always go to the SAME split:
       - burst photos taken seconds apart (IMG_20230917_141306, ..._1, ..._2)
       - Roboflow copies (xxx_jpg.rf.<hash>)
       - rotated / flipped copies (perceptual hash at 0/45/90/135/180/270 deg)
       - visually near-identical images (MobileNetV2 cosine similarity >= 0.97)
  4. Stratified GROUP split, about 70 / 15 / 15.
  5. Writes splits/<name>_{train,val,test}.csv, <name>_classes.json and
     <name>_split_report.json  (copy the counts into Table III of the paper).
"""
import argparse
import json
import os
import re
from datetime import datetime

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

import config

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
BURST = re.compile(r"(IMG_\d{8}_\d{6})")
RF = re.compile(r"^(.*?)(_jpg|_jpeg|_png)?\.rf\.[0-9a-f]+", re.I)


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    b = x.view(np.uint8).reshape(*x.shape, 8)
    return np.unpackbits(b, axis=-1).sum(-1)


def hash_int(img):
    return int(str(imagehash.phash(img)), 16)


def variant_hashes(img):
    out = []
    for flip in (False, True):
        base = ImageOps.mirror(img) if flip else img
        for ang in (0, 45, 90, 135, 180, 270):
            out.append(hash_int(base.rotate(ang) if ang else base))
    return np.array(out, dtype=np.uint64)


def deep_features(paths, batch=64):
    import tensorflow as tf
    m = tf.keras.applications.MobileNetV2(include_top=False, pooling="avg",
                                          input_shape=(224, 224, 3))
    feats = []
    for i in tqdm(range(0, len(paths), batch), desc="  deep features"):
        xs = [np.asarray(Image.open(p).convert("RGB").resize((224, 224)), dtype=np.float32)
              for p in paths[i:i + batch]]
        x = tf.keras.applications.mobilenet_v2.preprocess_input(np.stack(xs))
        feats.append(m.predict(x, verbose=0))
    f = np.concatenate(feats)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def df_before_drop_frac(bad, gs):
    return gs[gs.index.isin(bad)].sum() / gs.sum()


def burst_time(name):
    m = BURST.search(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "IMG_%Y%m%d_%H%M%S")
    except ValueError:
        return None


def prepare(name, root, exclude, a):
    root = str(root)
    if not os.path.isdir(root):
        raise SystemExit(f"[{name}] folder not found: {root}\n -> fix the path in config.py")
    classes = sorted(d for d in os.listdir(root)
                     if os.path.isdir(os.path.join(root, d)) and d not in exclude)
    rows = []
    for ci, c in enumerate(classes):
        for dp, _, fs in os.walk(os.path.join(root, c)):
            for f in sorted(fs):
                if os.path.splitext(f)[1].lower() in EXT:
                    rows.append((os.path.join(dp, f), c, ci))
    df = pd.DataFrame(rows, columns=["orig_path", "label", "label_id"])
    print(f"\n[{name}] {len(df)} images, {len(classes)} classes: {classes}")
    print(f"[{name}] excluded folders: {exclude}")
    print(df.label.value_counts().to_string())

    # ---- cache resized copies
    cache_root = os.path.join(str(config.CACHE_DIR), name)
    cpaths, ok = [], []
    for i, r in enumerate(tqdm(df.itertuples(), total=len(df), desc="  caching")):
        dst = os.path.join(cache_root, r.label, f"{i:06d}.jpg")
        if not os.path.exists(dst):
            try:
                im = ImageOps.exif_transpose(Image.open(r.orig_path)).convert("RGB")
                im.thumbnail((config.CACHE_SIZE, config.CACHE_SIZE))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                im.save(dst, quality=95)
            except Exception as e:                       # corrupt file -> skip
                print("  skip unreadable:", r.orig_path, e)
                ok.append(False); cpaths.append(""); continue
        ok.append(True); cpaths.append(os.path.abspath(dst))
    df["path"] = cpaths
    df = df[ok].reset_index(drop=True)

    uf = UnionFind(len(df))
    # ---- (a) filename-based groups: Roboflow copies and camera bursts
    stems = {}
    for i, f in enumerate(df.orig_path.map(os.path.basename)):
        m = RF.match(f)
        if m:
            stems.setdefault((df.label[i], m.group(1)), []).append(i)
    for idx in stems.values():
        for j in idx[1:]:
            uf.union(idx[0], j)
    times = [(burst_time(os.path.basename(p)), i) for i, p in enumerate(df.orig_path)]
    for c in classes:
        tl = sorted((t, i) for t, i in times if t is not None and df.label[i] == c)
        for (t0, i0), (t1, i1) in zip(tl, tl[1:]):
            if (t1 - t0).total_seconds() <= a.burst_sec:
                uf.union(i0, i1)
    # ---- (b) perceptual hash incl. rotations / flips
    canon = np.array([hash_int(Image.open(p)) for p in tqdm(df.path, desc="  phash")],
                     dtype=np.uint64)
    for i, p in enumerate(tqdm(df.path, desc="  rotations")):
        d = popcount64(variant_hashes(Image.open(p).convert("RGB"))[:, None] ^ canon[None, :]).min(0)
        for j in np.where(d <= a.hash_thr)[0]:
            if j != i:
                uf.union(i, int(j))
    # ---- (c) deep-feature near duplicates
    if a.deep_thr > 0:
        f = deep_features(list(df.path))
        for i in range(0, len(f), 512):
            ii, jj = np.where((f[i:i + 512] @ f.T) >= a.deep_thr)
            for x, y in zip(ii + i, jj):
                if x != y:
                    uf.union(int(x), int(y))
    df["group"] = [uf.find(i) for i in range(len(df))]
    cross = df.groupby("group").label.nunique()
    bad = set(cross[cross > 1].index)
    gs = df.group.value_counts()
    print(f"[{name}] unique photo groups: {df.group.nunique()} (from {len(df)} images); "
          f"groups found in >1 class: {len(bad)} ({int(df.group.isin(bad).sum())} images); "
          f"largest group: {gs.iloc[0]} images")
    os.makedirs(config.SPLITS_DIR, exist_ok=True)
    if bad:
        df[df.group.isin(bad)].to_csv(config.SPLITS_DIR / f"{name}_conflicts.csv", index=False)
        print(f"[{name}] same photo in two class folders -> dropped, see splits/{name}_conflicts.csv")
        df = df[~df.group.isin(bad)].reset_index(drop=True)
    big = df.group.value_counts()
    if len(bad) and df_before_drop_frac(bad, gs) > 0.05:
        print(f"[{name}] WARNING: many images were dropped as cross-class duplicates. "
              f"Grouping is probably too loose for this dataset; tell Claude.")
    if big.iloc[0] > 0.05 * len(df):
        print(f"[{name}] WARNING: largest group has {big.iloc[0]} images. If a split ends up "
              f"with missing classes, lower --burst_sec or raise --deep_thr.")

    # ---- stratified group split  (~70 / 15 / 15)
    # When a dataset has few, large photo groups (SLDD: ~150 leaves, each photographed
    # many times), one random group split can be very unbalanced. We try many random
    # seeds and keep the split whose per-class shares are closest to 70/15/15.
    # Only label COUNTS are used to choose, never model results, so this is not tuning.
    tot = df.label.value_counts()
    best = None
    for rs in range(a.seed, a.seed + a.split_tries):
        sg = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=rs)
        trval_i, test_i = next(sg.split(df, df.label_id, df.group))
        trval = df.iloc[trval_i].reset_index(drop=True)
        sg2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=rs)
        tr_i, va_i = next(sg2.split(trval, trval.label_id, trval.group))
        cand = {"train": trval.iloc[tr_i], "val": trval.iloc[va_i], "test": df.iloc[test_i]}
        score = 0.0
        for sp, target in (("val", 0.15), ("test", 0.15)):
            frac = cand[sp].label.value_counts().reindex(tot.index).fillna(0) / tot
            score += float((frac - target).abs().max())
        if best is None or score < best[0]:
            best = (score, rs, cand)
    _, chosen_rs, splits = best
    print(f"[{name}] chosen split seed {chosen_rs} (max class-share deviation {best[0]:.3f})")
    for s1 in splits:
        for s2 in splits:
            if s1 < s2:
                assert not (set(splits[s1].group) & set(splits[s2].group)), "leak!"

    rep = {"dataset": name, "source_folder": root, "split_seed": int(chosen_rs), "classes": classes, "excluded": exclude,
           "total_images": int(len(df)), "unique_groups": int(df.group.nunique()),
           "per_split": {}}
    for s, d in splits.items():
        d.to_csv(config.SPLITS_DIR / f"{name}_{s}.csv", index=False)
        rep["per_split"][s] = {c: int((d.label == c).sum()) for c in classes}
    json.dump(classes, open(config.SPLITS_DIR / f"{name}_classes.json", "w"))
    json.dump(rep, open(config.SPLITS_DIR / f"{name}_split_report.json", "w"), indent=2)
    print(pd.DataFrame(rep["per_split"]).to_string())
    for s, d in splits.items():
        missing = set(classes) - set(d.label)
        if missing:
            print(f"[{name}] WARNING: {s} split has no images of {missing}")


def main():
    config.go_to_project()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(config.DATASETS))
    # default: per-dataset values from config.py; give a value here to override all datasets
    ap.add_argument("--hash_thr", type=int, default=None)
    ap.add_argument("--deep_thr", type=float, default=None, help="0 = off")
    ap.add_argument("--burst_sec", type=int, default=None,
                    help="photos of the same class taken <= N s apart = same leaf")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_tries", type=int, default=200,
                    help="random group splits tried; the most balanced one is kept")
    a = ap.parse_args()
    for n in a.only:
        d = config.DATASETS[n]
        b = argparse.Namespace(**vars(a))
        for k, default in (("hash_thr", 6), ("deep_thr", 0.97), ("burst_sec", 3)):
            if getattr(b, k) is None:
                setattr(b, k, d.get(k, default))
        print(f"\n[{n}] grouping settings: hash_thr={b.hash_thr}, deep_thr={b.deep_thr}, "
              f"burst_sec={b.burst_sec}")
        prepare(n, d["root"], d["exclude"], b)
    print("\nDone. Split files are in", config.SPLITS_DIR)


if __name__ == "__main__":
    main()
