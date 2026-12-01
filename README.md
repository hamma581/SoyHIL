# SoyHIL: Leakage-Free Benchmarking and Class-Incremental Learning for Soybean Leaf and Seed Disease Recognition

Code, split files and trained weights for the paper
"Leakage-Free Benchmarking and Class-Incremental Learning for Soybean Leaf and Seed Disease Recognition with Lightweight YOLO Localization"
(S. H. Hassan, M. S. A. Shah, M. A. Shirazi, M. Y. Kim).

## What is in this repository

| Folder | Contents |
|---|---|
| `grouping/` | Duplicate grouping: perceptual hashes under rotation/flip, MobileNetV2 embeddings and burst-time links. These are combined into photo groups (connected components). |
| `splits/` | Group-aware train/validation/test split files for SLD, SSC and SLDD, the five group folds for SLDD, and the random image-level splits used in the leakage experiment. |
| `classification/` | Training of the CNN baselines and EfficientNet-B0 on the group splits (TensorFlow 2.21, Keras 3.13). |
| `incremental/` | Class-incremental learning SLD → SSC → SLDD: fine-tuning, exemplar replay, LwF, EWC and joint training. |
| `detection/` | Label fixing and selection scripts for the SLD boxes, the YOLO training scripts (`train_det2.py`: model comparison; `train_det3.py`: learning curve) and the timing script. |
| `results/` | JSON result files behind every table and figure. |
| `weights/` | Trained weights, also on Zenodo. |

## Datasets

The images are not redistributed. Download them from their original sources:

- SLD: Soybean Leaf Disease dataset [44]
- SSC: Soybean Seed Classification dataset [6]
- SLDD: Indian soybean single-leaf disease dataset [7], [45]

Then place them as described in `splits/README.md`. The split files list image file names only.

Our bounding boxes for 773 SLD images are released in YOLO format in `detection/labels/`. The boxes come from two annotation rounds and one annotator, and each image keeps the partition of its photo group: 605 training, 84 validation and 84 test images.

## Environment

- Classification and incremental learning: Python 3.13, TensorFlow 2.21.0, Keras 3.13.2
- Detection: PyTorch 2.11, Ultralytics 8.4.220
- All runs: Kaggle, NVIDIA Tesla T4 (16 GB)

```bash
pip install -r requirements.txt
```

## Reproducing the main results

```bash
# 1. photo groups and group-aware splits
python grouping/build_groups.py --dataset SLD
# 2. classification on the clean split
python classification/train.py --dataset SLD --model EfficientNetB0 --seeds 0 1 2 3 4
# 3. class-incremental learning (replay, M = 500, lambda = 1)
python incremental/run.py --strategy replay --M 500 --lam 1 --seeds 0 1 2
# 4. detection: four YOLO nano models, three seeds
python detection/train_det2.py --data data.yaml --configs YOLOv12n:640 YOLO11n:640 YOLOv10n:640 YOLOv8n:640 --seeds 0 1 2
# 5. detection learning curve
python detection/train_det3.py --data data.yaml --fractions 0.16 0.32 0.48 0.64 0.80 1.0 --seeds 0 1 2
```

Each script writes a JSON file to `results/`. The test partition is evaluated once per run and is never used for model selection.

## Citation

```bibtex
@article{hassan_soyhil,
  title   = {Leakage-Free Benchmarking and Class-Incremental Learning for Soybean Leaf and Seed Disease Recognition with Lightweight YOLO Localization},
  author  = {Hassan, Syed Hammad and Shah, Muhammad Soleman Ali and Shirazi, Muhammad Ayaz and Kim, Min Young},
  journal = {under review},
  year    = {2026}
}
```

## License

Code: MIT. Our bounding-box annotations: CC BY 4.0. The images keep the licenses of their original datasets.
