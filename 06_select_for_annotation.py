"""STEP 4-0: choose the SLD images you will annotate with boxes in Roboflow.

Run AFTER 01_prepare_splits.py (environment soy_tf). Press Run.

Why a script instead of picking images by hand:
  * SLD contains rotated copies of every photo. Annotating copies wastes your time
    and leaks into the test set, so only ONE image per photo group is picked.
  * Each file name starts with its split (train__ / val__ / test__), the SAME split as
    the classifier. 04_detection.py split reads it back, so detection test photos
    are never seen in training, and the full two-stage pipeline can be tested
    on one common test set.
  * Some Healthy images are included as background (you mark them "null", no boxes).

Output: <THESIS_ROOT>\\detection datasets\\SLD_to_annotate\\  (+ manifest.csv)
"""
import argparse
import os
import re
import shutil

import pandas as pd

import config

SHORT = {"Caterpillar": "cat", "Diabrotica speciosa": "dia", "Healthy": "hea"}


def main():
    config.go_to_project()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_damaged", type=int, default=500,
                    help="total Caterpillar + Diabrotica images to annotate")
    ap.add_argument("--healthy_frac", type=float, default=0.10,
                    help="extra Healthy images as background (no boxes)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = config.THESIS_ROOT / "detection datasets" / "SLD_to_annotate"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty. Delete it first if you want a new selection.")
    out.mkdir(parents=True, exist_ok=True)

    share = {"train": 0.70, "val": 0.15, "test": 0.15}
    rows = []
    for sp, frac in share.items():
        f = config.SPLITS_DIR / f"SLD_{sp}.csv"
        if not f.exists():
            raise SystemExit("Run 01_prepare_splits.py first.")
        df = pd.read_csv(f)
        one = df.groupby("group", as_index=False).first()          # one image per photo group
        want = {"Caterpillar": round(a.n_damaged * frac / 2),
                "Diabrotica speciosa": round(a.n_damaged * frac / 2)}
        want["Healthy"] = round(a.n_damaged * frac * a.healthy_frac)
        for c, k in want.items():
            pool = one[one.label == c]
            pick = pool.sample(min(k, len(pool)), random_state=a.seed)
            for r in pick.itertuples():
                stem = re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(os.path.basename(r.orig_path))[0])
                name = f"{sp}__{SHORT[c]}__g{r.group}__{stem}{os.path.splitext(r.orig_path)[1].lower()}"
                shutil.copy2(r.orig_path, out / name)
                rows.append({"file": name, "split": sp, "class_folder": c, "orig_path": r.orig_path})
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False)
    print(man.groupby(["split", "class_folder"]).size().unstack(fill_value=0))
    print(f"\n{len(man)} images copied to {out}")
    print("Next: upload this folder to Roboflow (see README, Step 4 / ANNOTATION_GUIDE.md).")


if __name__ == "__main__":
    main()
