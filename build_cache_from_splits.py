"""Rebuild cache/ from the released split files, without re-running the grouping.

Every row of splits/<DATASET>_{train,val,test}.csv gives the original image
(orig_path, relative to the dataset folder in config.DATASETS) and the cached
copy the training scripts read (path, relative to this folder). The cached copy
is made exactly as in 01_prepare_splits.py: EXIF orientation applied, RGB,
longest side reduced to config.CACHE_SIZE (256), JPEG quality 95.

    python build_cache_from_splits.py            # all three datasets
    python build_cache_from_splits.py --only SLD
"""
import argparse
import os

import pandas as pd
from PIL import Image, ImageOps

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(config.DATASETS))
    a = ap.parse_args()
    for name in a.only:
        root = str(config.DATASETS[name]["root"])
        if not os.path.isdir(root):
            raise SystemExit(f"[{name}] dataset folder not found: {root}\n -> set SOY_THESIS_ROOT or edit config.py")
        n = missing = 0
        for s in ("train", "val", "test"):
            df = pd.read_csv(config.SPLITS_DIR / f"{name}_{s}.csv")
            for r in df.itertuples():
                src = os.path.join(root, *r.orig_path.split("/"))
                dst = os.path.join(str(config.PROJECT_DIR), *r.path.split("/"))
                if os.path.exists(dst):
                    n += 1
                    continue
                if not os.path.exists(src):
                    missing += 1
                    continue
                im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
                im.thumbnail((config.CACHE_SIZE, config.CACHE_SIZE))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                im.save(dst, quality=95)
                n += 1
        print(f"[{name}] {n} cached images, {missing} originals not found")


if __name__ == "__main__":
    main()
