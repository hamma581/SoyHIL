"""Controlled leakage experiment: the SAME images with a RANDOM image-level split.

Most published soybean studies split images at random (often after augmentation).
To measure how much this inflates accuracy, we re-split exactly the same images
at image level, ignoring the photo groups, and train the SAME model with the SAME
code and settings. The only thing that changes is the split.

    python 09_random_split.py --dataset SLD           -> splits/SLD_rand_{train,val,test}.csv
    python 09_random_split.py --dataset SLDD --k 5    -> splits/SLDD_rf{0..4}_{train,val,test}.csv
                                                         (random 5-fold, same fold layout as 08)

It also reports the LEAK RATE: the share of test images whose photo group
(rotated copy / same leaf / burst shot) also appears in the training set.
"""
import argparse
import json
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import config


def leak_rate(tr, te):
    g = set(tr.group)
    return float(te.group.isin(g).mean())


def main():
    config.go_to_project()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="SLD")
    ap.add_argument("--k", type=int, default=1, help="1 = one 70/15/15 split, >1 = k-fold")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sd = config.SPLITS_DIR
    df = pd.concat([pd.read_csv(sd / f"{a.dataset}_{s}.csv") for s in ("train", "val", "test")],
                   ignore_index=True)
    report = {}
    if a.k == 1:
        tr, rest = train_test_split(df, test_size=0.30, stratify=df.label_id, random_state=a.seed)
        va, te = train_test_split(rest, test_size=0.50, stratify=rest.label_id, random_state=a.seed)
        name = f"{a.dataset}_rand"
        for s, d in (("train", tr), ("val", va), ("test", te)):
            d.to_csv(sd / f"{name}_{s}.csv", index=False)
        shutil.copy(sd / f"{a.dataset}_classes.json", sd / f"{name}_classes.json")
        report[name] = {"train": len(tr), "val": len(va), "test": len(te),
                        "test_leak_rate": leak_rate(tr, te), "val_leak_rate": leak_rate(tr, va)}
    else:
        skf = StratifiedKFold(n_splits=a.k, shuffle=True, random_state=a.seed)
        folds = [te for _, te in skf.split(df, df.label_id)]
        for k in range(a.k):
            idx = {"test": folds[k], "val": folds[(k + 1) % a.k],
                   "train": np.concatenate([folds[j] for j in range(a.k)
                                            if j not in (k, (k + 1) % a.k)])}
            name = f"{a.dataset}_rf{k}"
            for s, i in idx.items():
                df.iloc[i].to_csv(sd / f"{name}_{s}.csv", index=False)
            shutil.copy(sd / f"{a.dataset}_classes.json", sd / f"{name}_classes.json")
            tr, te = df.iloc[idx["train"]], df.iloc[idx["test"]]
            report[name] = {s: int(len(i)) for s, i in idx.items()}
            report[name]["test_leak_rate"] = leak_rate(tr, te)
    for n, r in report.items():
        print(n, r)
    json.dump(report, open(sd / f"{a.dataset}_random_split_report.json", "w"), indent=2)


if __name__ == "__main__":
    main()
