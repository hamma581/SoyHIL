"""Detection configs (model x image size x 3 seeds). Selection is done on VALIDATION mAP50;
test metrics are stored for every config but only the validation-selected one is the headline.
python train_det2.py --data DATA.yaml --configs YOLOv12n:960 YOLOv12s:640 YOLOv12s:960 --seeds 0 1 2"""
import argparse, json, os, numpy as np
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--configs", nargs="+", required=True)   # Model:imgsz
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--out", default="results2")
a = ap.parse_args()
root = os.path.dirname(os.path.abspath(a.data))
txt = open(a.data).read()
if "path: ." in txt:
    open(a.data, "w").write(txt.replace("path: .", f"path: {root}"))
W = {"YOLOv8n": "yolov8n.pt", "YOLOv10n": "yolov10n.pt", "YOLO11n": "yolo11n.pt", "YOLOv12n": "yolo12n.pt",
     "YOLOv12s": "yolo12s.pt", "YOLOv12m": "yolo12m.pt", "YOLO26n": "yolo26n.pt", "YOLO26s": "yolo26s.pt"}
os.makedirs(a.out, exist_ok=True)
jf = f"{a.out}/configs.json"
res = json.load(open(jf)) if os.path.exists(jf) else {}
P = os.path.abspath("runs_det2")
def metr(v):
    pc = {v.names[int(c)]: {"mAP50": float(v.box.ap50[i]), "mAP50-95": float(v.box.ap[i]),
                            "P": float(v.box.p[i]), "R": float(v.box.r[i])} for i, c in enumerate(v.box.ap_class_index)}
    return {"P": float(v.box.mp), "R": float(v.box.mr), "mAP50": float(v.box.map50), "mAP50-95": float(v.box.map), "per_class": pc}
for cfg in a.configs:
    name, sz = cfg.split(":"); sz = int(sz); key = f"{name}@{sz}"
    runs = res.get(key, {}).get("runs", [])
    done = {r["seed"] for r in runs}
    for s in a.seeds:
        if s in done:
            continue
        run = f"{name}_{sz}_s{s}"
        m = YOLO(W[name])
        m.train(data=a.data, epochs=a.epochs, imgsz=sz, batch=a.batch, seed=s, deterministic=True, patience=50,
                workers=2, project=P, name=run, exist_ok=True, verbose=False)
        best = YOLO(str(m.trainer.best))
        val = metr(best.val(data=a.data, split="val", imgsz=sz, batch=1, project=P, name=run + "_val", exist_ok=True))
        v = best.val(data=a.data, split="test", imgsz=sz, batch=1, project=P, name=run + "_test", exist_ok=True)
        test = metr(v)
        try: gf = float(get_flops(best.model, sz))
        except Exception: gf = None
        runs.append({"seed": s, "val": val, "test": test, "speed_ms": v.speed,
                     "params_M": sum(q.numel() for q in best.model.parameters()) / 1e6, "GFLOPs": gf})
        res[key] = {"runs": runs}
        json.dump(res, open(jf, "w"), indent=1)
    ms = lambda sp, k: (float(np.mean([r[sp][k] for r in runs])), float(np.std([r[sp][k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0)
    res[key]["summary"] = {sp: {k: ms(sp, k) for k in ("P", "R", "mAP50", "mAP50-95")} for sp in ("val", "test")}
    json.dump(res, open(jf, "w"), indent=1)
    print(key, "VAL mAP50 %.3f±%.3f" % res[key]["summary"]["val"]["mAP50"], "| TEST mAP50 %.3f±%.3f" % res[key]["summary"]["test"]["mAP50"])
