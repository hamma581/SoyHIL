"""Make ONE zip to upload to Kaggle (free GPU). Press Run.

Creates  <THESIS_ROOT>\\SoyHIL_kaggle.zip  with the code, splits/ and cache/
(the small 256-px copies, ~300 MB). Original datasets are NOT needed on Kaggle.
Then follow KAGGLE.md.
"""
import os
import zipfile

import config

SKIP_DIRS = {"__pycache__", "_quick_test", "results", "ckpt", "figures", ".vscode",
             "det_split", "runs_det"}

import sys
CODE_ONLY = "--code_only" in sys.argv          # small zip: only .py/.md files (~100 KB)
if CODE_ONLY:
    SKIP_DIRS |= {"cache", "splits"}
out = config.THESIS_ROOT / ("SoyHIL_code.zip" if CODE_ONLY else "SoyHIL_kaggle.zip")
root = config.PROJECT_DIR
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:     # jpgs are already compressed
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for f in fns:
            if f.endswith((".whl", ".zip")):
                continue
            full = os.path.join(dp, f)
            z.write(full, os.path.join("SoyHIL_project", os.path.relpath(full, root)))
            n += 1
print(f"{n} files -> {out}  ({out.stat().st_size / 1e6:.0f} MB)")
print("Next: upload this zip to Kaggle as a Dataset (see KAGGLE.md).")
