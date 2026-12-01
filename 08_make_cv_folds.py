"""k-fold GROUP cross-validation splits from an existing leakage-free split.

Why: SLDD has only ~155 distinct leaves. With one split the test set holds ~20
leaves, so test accuracy (~99%) and validation accuracy (~75-88%) disagree a lot.
Rotating every leaf group through the test set once gives a reliable mean +/- std.

Works on the laptop and on Kaggle: it only needs splits/<name>_{train,val,test}.csv
(they already contain the photo `group` column), no images.

For fold k:  test = fold k,  val = fold (k+1) mod K,  train = the other K-2 folds.
Writes splits/<name>_f<k>_{train,val,test}.csv and <name>_f<k>_classes.json.

    python 08_make_cv_folds.py --dataset SLDD --k 5
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config


def main():
    config.go_to_project()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="SLDD")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--tries", type=int, default=200)
    a = ap.parse_args()
    sd = config.SPLITS_DIR
    df = pd.concat([pd.read_csv(sd / f"{a.dataset}_{s}.csv") for s in ("train", "val", "test")],
                   ignore_index=True)
    tot = df.label.value_counts()
    best = None
    for rs in range(a.tries):                       # most class-balanced folds (counts only)
        sg = StratifiedGroupKFold(n_splits=a.k, shuffle=True, random_state=rs)
        folds = [te for _, te in sg.split(df, df.label_id, df.group)]
        score = max(float(((df.iloc[f].label.value_counts().reindex(tot.index).fillna(0) / tot)
                           - 1 / a.k).abs().max()) for f in folds)
        if best is None or score < best[0]:
            best = (score, rs, folds)
    score, rs, folds = best
    print(f"{a.dataset}: {df.group.nunique()} photo groups, {len(df)} images, "
          f"{a.k} folds (seed {rs}, max class-share deviation {score:.3f})")
    report = {}
    for k in range(a.k):
        parts = {"test": folds[k], "val": folds[(k + 1) % a.k],
                 "train": np.concatenate([folds[j] for j in range(a.k)
                                          if j not in (k, (k + 1) % a.k)])}
        name = f"{a.dataset}_f{k}"
        for s, idx in parts.items():
            df.iloc[idx].to_csv(sd / f"{name}_{s}.csv", index=False)
        shutil.copy(sd / f"{a.dataset}_classes.json", sd / f"{name}_classes.json")
        g = {s: set(df.iloc[i].group) for s, i in parts.items()}
        assert not (g["train"] & g["test"]) and not (g["val"] & g["test"]), "leak!"
        report[name] = {s: int(len(i)) for s, i in parts.items()}
        print(name, report[name])
    json.dump({"seed": rs, "folds": report}, open(sd / f"{a.dataset}_cv_report.json", "w"), indent=2)


if __name__ == "__main__":
    main()
