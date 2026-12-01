"""Learning curve (fraction of train images) + lenient localisation metrics, YOLOv12-n @640.
python train_det3.py --data DATA.yaml --fractions 0.25 0.5 0.75 1.0 --seeds 0 1 2"""
import argparse, glob, json, os, random, shutil
import numpy as np
from ultralytics import YOLO

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0.0

def ap_at(preds, gts, cls, thr):
    """preds: list of (img, cls, conf, box); gts: dict img -> list of (cls, box). VOC all-point AP."""
    P = sorted([p for p in preds if p[1] == cls], key=lambda x: -x[2])
    G = {k: [g[1] for g in v if g[0] == cls] for k, v in gts.items()}
    n = sum(len(v) for v in G.values())
    if n == 0: return float("nan")
    used = {k: [False] * len(v) for k, v in G.items()}
    tp = []
    for img, _, c, b in P:
        best, bj = 0.0, -1
        for j, g in enumerate(G.get(img, [])):
            if used[img][j]: continue
            o = iou(b, g)
            if o > best: best, bj = o, j
        if best >= thr: used[img][bj] = True; tp.append(1)
        else: tp.append(0)
    if not tp: return 0.0
    tp = np.array(tp); fp = 1 - tp
    rec = np.cumsum(tp) / n; prec = np.cumsum(tp) / (np.cumsum(tp) + np.cumsum(fp))
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

def auroc(pos, neg):
    if not pos or not neg: return float("nan")
    s = 0.0
    for p in pos:
        for n in neg: s += 1.0 if p > n else (0.5 if p == n else 0.0)
    return s / (len(pos) * len(neg))

def lenient(best, root, sz):
    imgs = sorted(glob.glob(f"{root}/test/images/*"))
    preds, gts, top = [], {}, {}
    for f in imgs:
        r = best.predict(f, conf=0.001, iou=0.6, imgsz=sz, verbose=False)[0]
        h, w = r.orig_shape
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            preds.append((f, int(k), float(c), b.tolist()))
        lab = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        g = []
        for l in open(lab):
            p = l.split()
            if len(p) >= 5:
                k, x, y, bw, bh = int(p[0]), *map(float, p[1:5])
                g.append((k, [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]))
        gts[f] = g
    byimg = {}
    for img, k, c, _ in preds: byimg.setdefault(img, []).append((c, k))
    out = {}
    for thr in (0.1, 0.3, 0.5):
        aps = [ap_at(preds, gts, c, thr) for c in (0, 1)]
        out[f"mAP@{thr}"] = float(np.nanmean(aps))
    pos, neg, ok, tot = [], [], 0, 0
    for f in imgs:
        mx = max([c for c, _ in byimg.get(f, [])], default=0.0)
        kind = os.path.basename(f).split("__")[1]
        if kind == "hea": neg.append(mx)
        else:
            pos.append(mx)
            if byimg.get(f):
                tot += 1; ok += (max(byimg[f])[1] == (0 if kind == "cat" else 1))
    out["AUROC_damage_vs_healthy"] = auroc(pos, neg)
    out["pest_type_acc_top_det"] = ok / tot if tot else float("nan")
    out["n_pos"], out["n_neg"] = len(pos), len(neg)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="results3")
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(a.data)); sz = 640
    os.makedirs(a.out, exist_ok=True)
    jf = f"{a.out}/curve.json"
    res = json.load(open(jf)) if os.path.exists(jf) else {}
    P = os.path.abspath("runs_det3")
    names = {0: "Caterpillar", 1: "Diabrotica speciosa"}
    for fr in a.fractions:
        key = f"{fr:.2f}"
        runs = res.get(key, {}).get("runs", [])
        done = {r["seed"] for r in runs}
        for s in a.seeds:
            if s in done: continue
            sub = os.path.abspath(f"subsets/f{key}_s{s}")
            shutil.rmtree(sub, ignore_errors=True)
            for sp in ("train", "val", "test"):
                for d in ("images", "labels"): os.makedirs(f"{sub}/{sp}/{d}")
            files = sorted(glob.glob(f"{root}/train/images/*"))
            rng = random.Random(1000 + s); chosen = []
            for kind in ("cat", "dia", "hea"):
                fk = [f for f in files if f"__{kind}__" in os.path.basename(f)]
                rng.shuffle(fk); chosen += fk[:max(1, round(fr * len(fk)))]
            for f in chosen:
                shutil.copy2(f, f"{sub}/train/images")
                shutil.copy2(f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt", f"{sub}/train/labels")
            for sp in ("val", "test"):
                for d in ("images", "labels"):
                    for f in glob.glob(f"{root}/{sp}/{d}/*"): shutil.copy2(f, f"{sub}/{sp}/{d}")
            yml = f"{sub}/data.yaml"
            open(yml, "w").write(f"path: {sub}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: Caterpillar\n  1: Diabrotica speciosa\n")
            m = YOLO("yolo12n.pt")
            m.train(data=yml, epochs=a.epochs, imgsz=sz, batch=a.batch, seed=s, deterministic=True, patience=50,
                    workers=2, project=P, name=f"f{key}_s{s}", exist_ok=True, verbose=False)
            best = YOLO(str(m.trainer.best))
            v = best.val(data=yml, split="test", imgsz=sz, batch=1, project=P, name=f"f{key}_s{s}_test", exist_ok=True)
            run = {"seed": s, "n_train": len(chosen), "P": float(v.box.mp), "R": float(v.box.mr),
                   "mAP50": float(v.box.map50), "mAP50-95": float(v.box.map)}
            try: run["lenient"] = lenient(best, sub, sz)
            except Exception as e: run["lenient_error"] = repr(e)
            runs.append(run); res[key] = {"runs": runs}
            json.dump(res, open(jf, "w"), indent=1)
            shutil.rmtree(sub, ignore_errors=True)
        print(key, "n_train", runs[0]["n_train"], "test mAP50 %.3f" % np.mean([r["mAP50"] for r in runs]))
