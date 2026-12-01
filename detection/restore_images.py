"""Unpack our YOLO labels (dataset_labels.zip -> dataset/) and put the SLD images next to them.

The images are not redistributed. Each label file name encodes its partition,
class, photo group and original SLD file name, e.g.
    train__cat__g1035__caterpillar_1930__jpg.rf.<hash>.txt
This script finds that photograph in the SLD dataset (through splits/SLD_*.csv),
checks that partition and photo group agree, and copies it to
detection/dataset/<split>/images/<same stem>.jpg, so Ultralytics pairs it with its label.

    python detection/restore_images.py
"""
import glob
import os
import re
import shutil
import sys
import zipfile

import pandas as pd
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import config  # noqa: E402

NAME = re.compile(r"^(train|val|test)__(cat|dia|hea)__g(\d+)__(.+?)_(jpg|jpeg|png)\.rf\.")


def key(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def main():
    if not os.path.isdir(os.path.join(HERE, "dataset")):   # labels ship as one zip (GitHub upload limit)
        zipfile.ZipFile(os.path.join(HERE, "dataset_labels.zip")).extractall(HERE)
    root = str(config.DATASETS["SLD"]["root"])
    if not os.path.isdir(root):
        raise SystemExit(f"SLD folder not found: {root}\n -> set SOY_THESIS_ROOT or edit config.py")
    df = pd.concat([pd.read_csv(config.SPLITS_DIR / f"SLD_{s}.csv").assign(split=s)
                    for s in ("train", "val", "test")])
    df["key"] = [key(os.path.splitext(os.path.basename(p))[0]) for p in df.orig_path]
    by_key = {k: r for k, r in zip(df.key, df.itertuples())}
    done = bad = 0
    for lab in sorted(glob.glob(os.path.join(HERE, "dataset", "*", "labels", "*.txt"))):
        stem = os.path.splitext(os.path.basename(lab))[0]
        m = NAME.match(os.path.basename(lab))
        r = by_key.get(key(m.group(4))) if m else None
        if r is None or r.split != m.group(1) or int(r.group) != int(m.group(3)):
            print("  no unique match:", os.path.basename(lab)); bad += 1; continue
        src = os.path.join(root, *r.orig_path.split("/"))
        dst = os.path.join(os.path.dirname(os.path.dirname(lab)), "images", stem + ".jpg")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im = Image.open(src)
        if im.getexif().get(0x0112, 1) != 1:          # apply EXIF orientation, as Roboflow auto-orient did
            ImageOps.exif_transpose(im).convert("RGB").save(dst, quality=95)
        else:
            shutil.copyfile(src, dst)
        done += 1
    print(f"{done} images restored, {bad} without a match (expected: 773 and 0)")


if __name__ == "__main__":
    main()
