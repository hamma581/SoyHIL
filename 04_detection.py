"""STEP 4: YOLO detection (separate environment: requirements_detection.txt).

    python 04_detection.py check  --data "<THESIS_ROOT>\\detection datasets\\soybean.v1i.yolov9"
    python 04_detection.py split      # re-split config.DET_RAW_DIR by photo (no leakage)
    python 04_detection.py train      # YOLOv8n / v10n / 11n / 12n on the same split, 3 seeds

`check` tells you whether a YOLO dataset is usable for a DETECTION paper:
  * how many boxes cover the whole image (x=y=0.5, w=h=1)  -> that is classification, not detection
  * how many photos appear in more than one split (Roboflow copies)  -> leakage
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
from collections import defaultdict

import numpy as np

import config

RF = re.compile(r"^(.*?)(_jpg|_jpeg|_png)?\.rf\.[0-9a-f]+", re.I)
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLIT_NAMES = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def stem_of(fname):
    base = os.path.splitext(os.path.basename(fname))[0]
    m = RF.match(base)
    return m.group(1) if m else base


def find_pairs(root):
    """Return list of (split, image_path, label_path) for a Roboflow/YOLO folder."""
    out = []
    for sp in ("train", "valid", "val", "test"):
        idir = os.path.join(root, sp, "images")
        ldir = os.path.join(root, sp, "labels")
        if not os.path.isdir(ldir):
            continue
        imgs = {os.path.splitext(f)[0]: os.path.join(idir, f)
                for f in (os.listdir(idir) if os.path.isdir(idir) else []) if f.lower().endswith(IMG_EXT)}
        for lf in glob.glob(os.path.join(ldir, "*.txt")):
            k = os.path.splitext(os.path.basename(lf))[0]
            out.append((SPLIT_NAMES[sp], imgs.get(k), lf))
    return out


def cmd_check(a):
    root = a.data or str(config.DET_RAW_DIR)
    pairs = find_pairs(root)
    if not pairs:
        sys.exit(f"No */labels/*.txt found under {root}")
    n_box = n_full = 0
    cls = defaultdict(int)
    per_split = defaultdict(set)
    missing_img = 0
    for sp, img, lab in pairs:
        per_split[sp].add(stem_of(lab))
        missing_img += img is None
        for line in open(lab):
            p = line.split()
            if len(p) < 5:
                continue
            n_box += 1
            cls[int(p[0])] += 1
            w, h = float(p[3]), float(p[4])
            n_full += (w > 0.95 and h > 0.95)
    print(f"Dataset: {root}")
    for sp, s in per_split.items():
        print(f"  {sp:5s}: {sum(1 for x in pairs if x[0]==sp)} label files, {len(s)} unique photos")
    print(f"  label files without image: {missing_img}")
    print(f"  boxes per class id: {dict(cls)}")
    frac = n_full / max(n_box, 1)
    print(f"  boxes covering the WHOLE image: {n_full}/{n_box} ({frac:.0%})")
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = per_split[s1] & per_split[s2]
        print(f"  same photo in {s1} and {s2}: {len(inter)}")
    print()
    if frac > 0.5:
        print("  !! NOT a detection dataset: most boxes are the full image. Results from it\n"
              "     measure image classification, not localization. Do not report it as detection.")
    if any(per_split[a_] & per_split[b_] for a_, b_ in (("train", "val"), ("train", "test"))):
        print("  !! LEAKAGE: copies of the same photo are in different splits. Run `split` first.")


def cmd_split(a):
    root = a.data or str(config.DET_RAW_DIR)
    pairs = [p for p in find_pairs(root) if p[1] is not None]
    if not pairs:
        sys.exit(f"No image/label pairs under {root}. Export your Roboflow project there "
                 f"(format: YOLOv11/YOLOv8, NO augmentation).")
    groups = defaultdict(list)
    for _, img, lab in pairs:
        groups[stem_of(img)].append((img, lab))
    keys = sorted(groups)
    n = len(keys)
    # Images chosen by 06_select_for_annotation.py carry their split in the file name
    # (train__..., val__..., test__...), so detection uses the SAME photos as the
    # classifier's test set. Otherwise fall back to a random 70/15/15 split by photo.
    pref = {k: k.split("__", 1)[0] for k in keys}
    if all(v in ("train", "val", "test") for v in pref.values()):
        assign = pref
        print("Using the split stored in the file names (same as classification split).")
    else:
        rng = np.random.default_rng(a.seed)
        rng.shuffle(keys)
        cut1, cut2 = int(0.70 * n), int(0.85 * n)
        assign = {k: ("train" if i < cut1 else "val" if i < cut2 else "test")
                  for i, k in enumerate(keys)}
    out = str(config.DET_SPLIT_DIR)
    if os.path.exists(out):
        shutil.rmtree(out)
    counts = defaultdict(int)
    for k, items in groups.items():
        sp = assign[k]
        # keep ONE copy per photo in val/test (Roboflow may have made several)
        for img, lab in (items if sp == "train" else items[:1]):
            for sub, src in (("images", img), ("labels", lab)):
                d = os.path.join(out, sp, sub)
                os.makedirs(d, exist_ok=True)
                shutil.copy2(src, d)
            counts[sp] += 1
    names = list(config.DET_CLASSES)
    src_yaml = os.path.join(root, "data.yaml")
    if os.path.exists(src_yaml):                     # take class order from the Roboflow export
        import yaml as _y
        nm = _y.safe_load(open(src_yaml)).get("names")
        names = list(nm.values()) if isinstance(nm, dict) else list(nm)
    print("classes:", names)
    yaml = (f"path: {out}\ntrain: train/images\nval: val/images\ntest: test/images\n"
            f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(names)))
    open(os.path.join(out, "data.yaml"), "w").write(yaml)
    print(f"{n} unique photos -> {dict(counts)} images. Wrote {os.path.join(out, 'data.yaml')}")


def cmd_train(a):
    from ultralytics import YOLO
    data = a.data or str(config.DET_SPLIT_DIR / "data.yaml")
    if not os.path.exists(data):
        sys.exit(f"{data} not found. Run:  python 04_detection.py split")
    models = {"YOLOv8n": "yolov8n.pt", "YOLOv10n": "yolov10n.pt",
              "YOLO11n": "yolo11n.pt", "YOLOv12n": "yolo12n.pt"}
    os.makedirs("results/detection", exist_ok=True)
    allres = {}
    for name in a.models:
        runs = []
        for s in a.seeds:
            run = f"{name}_s{s}"
            YOLO(models[name]).train(data=data, epochs=a.epochs, imgsz=640, batch=a.batch, seed=s,
                                     deterministic=True, patience=50, workers=a.workers,
                                     project="runs_det", name=run, exist_ok=True)
            best = YOLO(f"runs_det/{run}/weights/best.pt")
            v = best.val(data=data, split="test", imgsz=640, batch=1, workers=a.workers,
                         project="runs_det", name=run + "_test", exist_ok=True, plots=True)
            per_class = {best.names[int(c)]: {"P": float(v.box.p[i]), "R": float(v.box.r[i]),
                                              "mAP50": float(v.box.ap50[i]), "mAP50-95": float(v.box.ap[i])}
                         for i, c in enumerate(v.box.ap_class_index)}
            info = best.info(verbose=False) or (None, 0, None, None)
            runs.append({"seed": s, "P": float(v.box.mp), "R": float(v.box.mr),
                         "mAP50": float(v.box.map50), "mAP50-95": float(v.box.map),
                         "per_class": per_class, "speed_ms": v.speed,
                         "params_M": info[1] / 1e6 if info[1] else None, "GFLOPs": info[3]})
        allres[name] = {"summary_mean_std": {
            k: (float(np.mean([r[k] for r in runs])),
                float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0)
            for k in ("P", "R", "mAP50", "mAP50-95")}, "runs": runs}
        print(name, allres[name]["summary_mean_std"])
        json.dump(allres, open("results/detection/yolo_comparison.json", "w"), indent=1)


def main():
    config.go_to_project()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "split", "train"])
    ap.add_argument("--data", default=None)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.DET_SEEDS)
    ap.add_argument("--models", nargs="+", default=["YOLOv8n", "YOLOv10n", "YOLO11n", "YOLOv12n"])
    a = ap.parse_args()
    {"check": cmd_check, "split": cmd_split, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
