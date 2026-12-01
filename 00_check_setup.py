"""STEP 0: press Run first. Checks Python, libraries, GPU and every dataset path."""
import importlib
import os
import sys

import config

print("Python:", sys.version.split()[0], "| project:", config.PROJECT_DIR)
ok = True
for lib in ["numpy", "pandas", "sklearn", "PIL", "imagehash", "matplotlib", "tqdm", "tensorflow"]:
    try:
        m = importlib.import_module(lib)
        print(f"  [ok] {lib} {getattr(m, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  [MISSING] {lib}  -> pip install -r requirements_classification.txt  ({e})")

try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    print("  TensorFlow GPU:", gpus if gpus else "NONE (will run on CPU = very slow; see README)")
except Exception:
    pass

print("\nDatasets (from config.py):")
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
for name, d in config.DATASETS.items():
    root = str(d["root"])
    if not os.path.isdir(root):
        ok = False
        print(f"  [NOT FOUND] {name}: {root}")
        continue
    print(f"  [ok] {name}: {root}")
    for c in sorted(os.listdir(root)):
        p = os.path.join(root, c)
        if not os.path.isdir(p):
            continue
        n = sum(f.lower().endswith(EXT) for _, _, fs in os.walk(p) for f in fs)
        tag = "EXCLUDED" if c in d["exclude"] else "used"
        print(f"        {c:40s} {n:6d} images   ({tag})")

det = str(config.DET_RAW_DIR)
print("\nDetection export folder:", det, "->", "found" if os.path.isdir(det) else
      "NOT FOUND yet (needed only for step 4, see README 'Detection')")
print("\nALL GOOD - run 01_prepare_splits.py" if ok else "\nFix the items above first.")
