"""Publication figures (300 dpi, vector PDF too) and table rows from results/.

  python 05_make_figures_tables.py
Produces figures/ and tables.md. Paste the numbers into the manuscript
wherever it shows a yellow [[...]] placeholder.
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
config.go_to_project()

plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 300,
                     "savefig.bbox": "tight"})
os.makedirs("figures", exist_ok=True)
lines = []


def pm(ms, scale=100, d=2):
    m, s = ms
    return f"{m*scale:.{d}f} ± {s*scale:.{d}f}"


def cm_plot(cm, classes, title, path):
    cm = np.asarray(cm)
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]*100:.1f}%)", ha="center", va="center",
                    fontsize=6, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.savefig(path + ".png"); fig.savefig(path + ".pdf"); plt.close(fig)


# ---------------- classification: per-class table + CM of the median seed
for ds in ("SLD", "SSC", "SLDD", "SLD_rand", "SSC_rand"):   # *_rand = random (leaky) split
    files = sorted(glob.glob(f"results/{ds}/*.json"))
    if not files:
        continue
    lines.append(f"\n## {ds}\n| Model | Params | VAL acc (%) | Acc (%) | Macro-P | Macro-R | Macro-F1 | ms/img |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for f in files:
        r = json.load(open(f)); s = r["summary_mean_std"]
        va = pm(s["val_accuracy"]) if "val_accuracy" in s else "n/a"
        lines.append(f"| {r['arch']}/{r['variant']} | {s['params']/1e6:.2f}M | {va} | {pm(s['accuracy'])} | "
                     f"{pm(s['macro_precision'])} | {pm(s['macro_recall'])} | {pm(s['macro_f1'])} | "
                     f"{s['inference_ms'][0]:.2f} |")
        if r["arch"].startswith("hybrid") and r["variant"] == "full":
            accs = [x["accuracy"] for x in r["runs"]]
            med = r["runs"][int(np.argsort(accs)[len(accs) // 2])]
            cm_plot(med["confusion_matrix"], r["classes"], f"{ds} (test, seed {med['seed']})",
                    f"figures/cm_{ds}_{r['arch']}")
            lines.append(f"\nPer-class ({r['arch']}, seed {med['seed']}, n_test={med['n_test']}):")
            lines.append("| Class | Precision | Recall | F1 | Support |\n|---|---|---|---|---|")
            for c, v in med["per_class"].items():
                lines.append(f"| {c} | {v['precision']:.4f} | {v['recall']:.4f} | "
                             f"{v['f1']:.4f} | {v['support']} |")

# ---------------- k-fold CV (e.g. SLDD_f0 ... SLDD_f4): mean +/- std over folds
cv = {}
for f in glob.glob("results/*_f[0-9]/*_full.json") + glob.glob("results/*_rf[0-9]/*_full.json"):
    r = json.load(open(f)); d = r["dataset"]
    base = d.rsplit("_rf", 1)[0] + " (RANDOM folds)" if "_rf" in d else d.rsplit("_f", 1)[0]
    cv.setdefault((base, r["arch"]), []).append(r["summary_mean_std"])
if cv:
    lines.append("\n## k-fold group cross-validation (one seed per fold)\n"
                 "| Dataset | Model | Folds | VAL acc (%) | Test acc (%) | Macro-F1 (%) |")
    lines.append("|---|---|---|---|---|---|")
    for (base, arch), ss in sorted(cv.items()):
        def ms(key):
            v = [x[key][0] for x in ss if key in x]
            return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0) if v else (np.nan, 0)
        lines.append(f"| {base} | {arch} | {len(ss)} | {pm(ms('val_accuracy'))} | "
                     f"{pm(ms('accuracy'))} | {pm(ms('macro_f1'))} |")

# ---------------- incremental
inc = sorted(glob.glob("results/incremental/*.json"))
if inc:
    lines.append("\n## Incremental (SLD→SSC→SLDD)\n| Strategy | Memory | ACC | AIA | FGT ↓ | BWT |")
    lines.append("|---|---|---|---|---|---|")
    for f in inc:
        r = json.load(open(f)); s = r["summary_mean_std"]
        lines.append(f"| {os.path.basename(f)[:-5]} | {r['args']['memory'] if 'replay' in f else 0} | "
                     f"{pm(s['ACC'])} | {pm(s['AIA'])} | {pm(s['FGT'])} | {pm(s['BWT'])} |")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for f in inc:
        r = json.load(open(f))
        R = np.mean([np.array(x["R"]) for x in r["runs"]], 0)
        ax.plot(range(1, len(R) + 1), [R[t, :t + 1].mean() * 100 for t in range(len(R))],
                marker="o", label=os.path.basename(f)[:-5])
    ax.set_xlabel("Number of tasks learned"); ax.set_ylabel("Avg. accuracy on seen tasks (%)")
    ax.set_xticks([1, 2, 3], ["SLD", "+SSC", "+SLDD"]); ax.grid(alpha=.3)
    ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.savefig("figures/incremental_curve.png"); fig.savefig("figures/incremental_curve.pdf")

# ---------------- detection
det = "results/detection/yolo_comparison.json"
if os.path.exists(det):
    r = json.load(open(det))
    lines.append("\n## Detection (same split)\n| Model | P | R | mAP50 | mAP50-95 |\n|---|---|---|---|---|")
    for k, v in r.items():
        s = v["summary_mean_std"]
        lines.append(f"| {k} | {pm(s['P'],1,3)} | {pm(s['R'],1,3)} | {pm(s['mAP50'],1,3)} | "
                     f"{pm(s['mAP50-95'],1,3)} |")

open("tables.md", "w").write("\n".join(lines))
print("\n".join(lines))
