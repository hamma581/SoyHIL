# Box annotation guide (Option A): SLD damage detection

Time needed: about 500 images × ~1 minute ≈ 8–10 hours. You can do it over several days, because Roboflow saves your work.

---------------------------------------------------------------------------
## Part 1: choose the images (5 minutes)
1. Run `01_prepare_splits.py` first (if you haven't already).
2. Open `06_select_for_annotation.py` in VS Code and press ▶.
3. It creates **<THESIS_ROOT>\detection datasets\SLD_to_annotate** with about 550 images:
   * ~250 Caterpillar + ~250 Diabrotica (one per photo, no rotated copies)
   * ~50 Healthy (background images; you won't draw boxes on these)
   * file names start with `train__`, `val__` or `test__`. **Do not rename the files.**

## Part 2: Roboflow project (10 minutes)
1. Go to https://roboflow.com → sign up (free).
2. **Create New Project** → Project type: **Object Detection** →
   Name: `SLD-damage` → Annotation group: `damage`.
3. **Upload** → drag the whole `SLD_to_annotate` folder (not `manifest.csv`) → **Save and Continue**.
4. Roboflow asks how to assign images → choose **"Annotate myself" / "Start manually"**.

## Part 3: draw boxes
Create exactly these two classes, spelled exactly like this:
* `Caterpillar`
* `Diabrotica speciosa`

The class is given by the file name: `__cat__` = Caterpillar, `__dia__` = Diabrotica speciosa.

**What to draw** (be consistent: same rule on every image):

| Draw a box around… | Don't draw a box around… |
|---|---|
| each separate **damaged area**: chewed holes, eaten leaf edges (Caterpillar) or groups of small round shot-holes (Diabrotica) | the whole leaf (unless almost the whole leaf is eaten) |
| a **cluster** of holes that touch or are very close: one box around the cluster | healthy leaf parts, shadows, soil, sky |
| damage that is partly cut off at the image border: box the visible part | tiny dots you can't clearly see as damage at normal zoom |

Rules:
* Keep the box **tight**: edges touch the damage, with little extra green.
* Holes that are clearly far apart get **separate boxes**.
* If you can't decide whether something is damage, **skip it**.
* `__hea__` (Healthy) images: press **"Mark Null"** (no objects). Don't skip them; they teach YOLO what "no damage" looks like.
* Shortcut: press **B** for the box tool, **Enter**/arrow keys for the next image.

Roboflow's "Label Assist" (auto boxes) is allowed after ~150 manual images, but **check and correct every
box yourself**. Wrong automatic boxes = wrong results.

Rough check: after 50 images, count your boxes. If one image has 30 tiny boxes and another
similar image has 2 big ones, your rule is not consistent. Fix it now, not after 500 images.

## Part 4: export (5 minutes)
1. When all images are annotated → **Generate** (new dataset version):
   * Train/Valid/Test split: anything (the script uses the split stored in the file names).
   * **Preprocessing:** remove "Resize" (keep only Auto-Orient).
   * **Augmentation: NONE.** (Important: augmentation here = rotated copies again = leakage.)
2. **Export Dataset** → Format **YOLOv11** (or YOLOv8) → **Download zip to computer**.
3. Unzip it so this folder exists:
   `<THESIS_ROOT>\detection datasets\SLD_boxes_roboflow\` with `data.yaml`, `train\`, `valid\`, `test\` inside.

## Part 5: train (soy_yolo environment)
In the VS Code terminal (interpreter **soy_yolo**):
```bat
python 04_detection.py check
python 04_detection.py split
python 04_detection.py train
```
`check` must show **0% whole-image boxes** and **0 same photos** in different splits after `split`.
Training 4 YOLO models × 3 seeds × 200 epochs takes several hours on GPU.

## For the paper (write this down while you annotate)
* who annotated (your name), tool (Roboflow), date
* number of images and boxes per class (printed by `check`)
* the box rule above (one sentence)
* best: let a second person re-annotate ~50 test images and report the agreement. Reviewers like this.
