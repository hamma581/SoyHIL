# SoyHIL: leakage-free soybean disease benchmark, class-incremental learning and YOLO localization

Code and split files for the paper

> S. H. Hassan, M. S. A. Shah, M. A. Shirazi, M. Y. Kim, "Leakage-Free Benchmarking and Class-Incremental Learning for Soybean Leaf and Seed Disease Recognition with Lightweight YOLO Localization" (under review).

The most important part of this repository is `splits/`. Use it to train and test on exactly our leakage-free partitions. In these partitions, rotated copies, burst photographs and near-duplicates of one object always stay in the same partition.

## Repository layout

| Path | Contents |
|---|---|
| `splits/` | Group-aware train/val/test split of SLD, SSC and SLDD. Each row gives the original image (`orig_path`, relative to the dataset folder), its class, the cached copy used for training (`path`) and its photo group (`group`). `*_conflicts.csv` lists photo groups that appear in two class folders; these were removed. `*_split_report.json` gives class counts and the split seed. |
| `config.py` | Paths, grouping thresholds per dataset (paper Table III), seeds and settings. |
| `01_prepare_splits.py` | Duplicate grouping (perceptual hashes under rotation/flip, MobileNetV2 embeddings, burst time) and group-aware splitting. Writes `splits/` and `cache/`. |
| `build_cache_from_splits.py` | Rebuilds `cache/` from the released split files, without re-running the grouping. |
| `08_make_cv_folds.py` | Five group folds for SLDD. |
| `09_random_split.py` | Random image-level splits and the leak rate, for the leakage experiment (paper Table IV). |
| `02_train_classifier.py`, `models.py` | CNN baselines, EfficientNet-B0 and the EfficientNet-B0 + Transformer variants. |
| `03_incremental.py` | Class-incremental learning SLD → SSC → SLDD: fine-tuning, exemplar replay, LwF, EWC and joint training. |
| `run_all.py` | Runs all classification and incremental experiments in order. Finished runs are skipped. |
| `04_detection.py` | YOLO dataset checks, photo-level split and training of YOLOv8-n/v10-n/11-n/12-n. |
| `06_select_for_annotation.py`, `11_select_more_train.py` | Selection of the SLD images for box annotation (rounds 1 and 2; one image per photo group, partition kept). |
| `detection/dataset_labels.zip` | **Our bounding boxes** (unpacked to `detection/dataset/` by `restore_images.py`) in YOLO format: 773 SLD images, 605 / 84 / 84 (train / val / test), 2,498 / 512 / 278 boxes; classes 0 = Caterpillar, 1 = Diabrotica speciosa; healthy images have empty label files. Each partition is the photo-group partition of the classifier, so detection is leakage-free too. |
| `detection/restore_images.py` | Copies the matching SLD photographs next to the labels (the images are not redistributed). |
| `detection/train_det2.py`, `detection/train_det3.py` | Detector comparison (paper Tables VIII–IX) and learning curve (Fig. 4). |
| `docs/annotation_protocol.md` | How the boxes were drawn in Roboflow. |
| `05_make_figures_tables.py` | Figures and table rows from `results/`. |
| `results/detection/` | Raw results behind paper Tables VIII–IX and Fig. 4 (605 training images, three seeds). |
| `figures/make_fig4.py` | Draws Fig. 4 from `results/detection/learning_curve_605.json`. |

## Datasets

The images are not redistributed. Download them from their original sources (see the paper's references):

- **SLD**: Soybean Leaf Disease dataset (Caterpillar, Diabrotica speciosa, Healthy)
- **SSC**: Soybean Seed Classification dataset (five seed conditions)
- **SLDD**: Indian soybean single-leaf disease dataset (folders `5.root_images` and `Leaf Images All (Raw)` excluded)

Put them in one folder (here called `THESIS_ROOT`) with the layout given at the top of `config.py`. Then point the code to it:

```bash
export SOY_THESIS_ROOT=/path/to/THESIS_ROOT      # Windows: set SOY_THESIS_ROOT=D:\path\to\THESIS_ROOT
```

If the variable is not set, the code looks in the folder that contains this repository.

## Quick start

```bash
pip install -r requirements.txt
python 00_check_setup.py                  # checks libraries, GPU and dataset paths
python build_cache_from_splits.py         # our exact splits -> cache/ (resized copies, 256 px)

# classification on the clean split (EfficientNet-B0, 5 seeds)
python 02_train_classifier.py --dataset SLD --arch EfficientNetB0 --seeds 0 1 2 3 4

# class-incremental learning with replay (M = 500, lambda = 1), 3 seeds
python 03_incremental.py --strategy replay --memory 500 --lam 1

# everything (classification, baselines, incremental)
python run_all.py
```

Detection:

```bash
python detection/restore_images.py        # unpack labels + SLD photos -> detection/dataset/
cd detection
python train_det2.py --data dataset/data.yaml --configs YOLO11n:640 YOLOv12n:640 YOLOv10n:640 YOLOv8n:640 --seeds 0 1 2
python train_det3.py --data dataset/data.yaml --fractions 0.16 0.32 0.48 0.64 0.80 1.0 --seeds 0 1 2
```

To redo the grouping from scratch instead of using our split files, run `python 01_prepare_splits.py`.

Rules followed by every script: augmentation only on training batches, model selection on validation, and the test partition evaluated once per run.

## Environment used for the paper

Kaggle, NVIDIA Tesla T4 (16 GB). TensorFlow 2.21.0, Keras 3.13.2, Python 3.13 for classification and incremental learning. PyTorch 2.11 and Ultralytics 8.4.220 for detection.

## License

Code: MIT (see `LICENSE`). The images keep the licenses of their original datasets.

## Citation

See `CITATION.cff`. Please cite the paper if you use the splits or the code.
