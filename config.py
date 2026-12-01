"""ALL paths and settings live here. If you move the folders, change only this file.

Expected folder layout under THESIS_ROOT (set the environment variable SOY_THESIS_ROOT,
or put the datasets in a folder next to this project):
  <THESIS_ROOT>\\dataset\\soybean leaf disease dataset\\soybean.leaf.dataset\\{Caterpillar, Diabrotica speciosa, Healthy}
  <THESIS_ROOT>\\dataset\\Soybean Seeds\\Soybean Seeds\\{Broken..., Immature..., Intact..., Skin-damaged..., Spotted...,
                                                       Part of the original soybean images  <- excluded}
  <THESIS_ROOT>\\dataset\\An indian soybean leaf dataset\\Single_Healthy_leaf\\{1.Healthy ... 6.Bacterial leaf Blight,
                                                       5.root_images, Leaf Images All (Raw)  <- excluded}
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- folders
THESIS_ROOT = Path(os.environ.get("SOY_THESIS_ROOT", Path(__file__).resolve().parent.parent))
PROJECT_DIR = Path(__file__).resolve().parent          # this folder (SoyHIL_project)

DATASETS = {
    "SLD": {
        "root": THESIS_ROOT / "dataset" / "soybean leaf disease dataset" / "soybean.leaf.dataset",
        "exclude": [],
        # field photos + rotated copies (45/90/180 deg) made by the dataset authors
        "hash_thr": 6, "deep_thr": 0.97, "burst_sec": 3,
    },
    "SSC": {
        "root": THESIS_ROOT / "dataset" / "Soybean Seeds" / "Soybean Seeds",
        # mixed / un-labelled original photos, not a seed condition
        "exclude": ["Part of the original soybean images"],
        # single seeds on a plain background: different seeds look alike, so only
        # (near-)identical files are grouped; deep features would chain everything
        "hash_thr": 2, "deep_thr": 0, "burst_sec": 0,
    },
    "SLDD": {
        "root": THESIS_ROOT / "dataset" / "An indian soybean leaf dataset" / "Single_Healthy_leaf",
        # not leaf-disease classes; the Raw folder duplicates the other folders
        "exclude": ["5.root_images", "Leaf Images All (Raw)"],
        # 3-5 burst photos per leaf (same second / 1-2 s apart), ~10-20 s to the next leaf;
        # plain white background, so deep features are switched off
        "hash_thr": 4, "deep_thr": 0, "burst_sec": 3,
    },
}
TASK_ORDER = ["SLD", "SSC", "SLDD"]           # incremental learning order

# Detection data. Must be a YOLO export of SLD leaf images with REAL boxes
# around the damaged areas (see README, section "Detection").
# Export it from Roboflow WITHOUT augmentation into this folder:
DET_RAW_DIR = THESIS_ROOT / "detection datasets" / "SLD_boxes_roboflow"
DET_CLASSES = ["Caterpillar", "Diabrotica speciosa"]

# ---------------------------------------------------------------- outputs (inside the project)
SPLITS_DIR = PROJECT_DIR / "splits"
CACHE_DIR = PROJECT_DIR / "cache"            # resized copies (originals are never touched)
# The released split CSVs store cache paths relative to this folder; common.load_split()
# maps everything after "\cache\" onto CACHE_DIR, so no CSV editing is needed.
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"
DET_SPLIT_DIR = PROJECT_DIR / "det_split"

# ---------------------------------------------------------------- settings
CACHE_SIZE = 256        # longest side of cached images (model input is 128)
IMG_SIZE = 128
SEEDS = [0, 1, 2, 3, 4]             # proposed model + ablations
BASELINE_SEEDS = [0, 1, 2]          # 5 ImageNet CNN baselines (expensive)
INC_SEEDS = [0, 1, 2]
DET_SEEDS = [0, 1, 2]
BASELINES = ["ResNet50", "DenseNet121", "MobileNetV2", "EfficientNetB0", "ConvNeXtTiny"]
ABLATIONS = ["no_attention", "no_residual", "no_layernorm", "cnn_only", "attention_only"]


def go_to_project():
    """Make every script write results/, figures/, ckpt/ inside the project.
    Quick test runs (run_all.py --quick) go to _quick_test/ so they never mix with real results."""
    work = PROJECT_DIR / "_quick_test" if os.environ.get("SOY_QUICK") == "1" else PROJECT_DIR
    work.mkdir(exist_ok=True)
    os.chdir(work)
