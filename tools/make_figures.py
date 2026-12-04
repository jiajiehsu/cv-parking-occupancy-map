"""Report figures -> report/fig_*.png  (charts from saved results; qualitative panels re-run the detectors once)."""
import sys, json, os, cv2
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "src")
os.makedirs("report", exist_ok=True)
R = json.load(open("outputs/sam3_pucpr.json")); HO = json.load(open("outputs/heldout_pucpr.json")); SW = json.load(open("outputs/sweep_pucpr.json"))
plt.rcParams.update({"font.size": 11})

# ---- fig 1: accuracy vs speed (held-out mean of the two unseen days) ----
pts = {
    "YOLO11x tiled": ([HO["2012-10-11 Rainy | best (yolo11x tiled)"], HO["2012-11-08 Cloudy | best (yolo11x tiled)"]], "#1f77b4", "o"),
    "YOLO11m 1920": ([HO["2012-10-11 Rainy | fast (yolo11m 1920)"], HO["2012-11-08 Cloudy | fast (yolo11m 1920)"]], "#1f77b4", "s"),
    "SAM 3 tiled": ([R["exp3_tiling"]["heldout"]["2012-10-11 Rainy | tiled"], R["exp3_tiling"]["heldout"]["2012-11-08 Cloudy | tiled"]], "#d62728", "o"),
    "SAM 3": ([R["heldout"]["2012-10-11 Rainy | car thr 0.2"], R["heldout"]["2012-11-08 Cloudy | car thr 0.2"]], "#d62728", "s"),
}
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
for name, (vs, c, m) in pts.items():
    acc = 100 * np.mean([v["slot_accuracy"] for v in vs]); fps = np.mean([v["fps"] for v in vs])
    ax.scatter(fps, acc, s=120, c=c, marker=m, zorder=3); ax.annotate("%s\n%.1f%%, %.2f fps" % (name, acc, fps), (fps, acc), textcoords="offset points", xytext=(8, -14), fontsize=9)
d = SW["yolo11m_1280 fp0.5 mc0.25"]; ax.scatter(d["fps"], 100 * d["slot_accuracy"], s=120, c="grey", marker="x")
ax.annotate("YOLO11m default\n(selection day) %.0f%%" % (100 * d["slot_accuracy"]), (d["fps"], 100 * d["slot_accuracy"]), textcoords="offset points", xytext=(-110, 6), fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("speed (frames/s, RTX 4060 Ti, log scale)"); ax.set_ylabel("slot accuracy (%)")
ax.set_title("PKLot PUCPR, held-out days (Rainy 10-11, Cloudy 11-08)"); ax.grid(alpha=0.3); ax.set_ylim(45, 102)
fig.tight_layout(); fig.savefig("report/fig_accuracy_speed.png"); plt.close(fig)

# ---- fig 2: prompt comparison ----
sel = R["selection_2012-10-29"]
prompts = ["car", "vehicle", "parked car"]
fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=150)
x = np.arange(len(prompts)); w = 0.36
for k, (thr, col) in enumerate(((0.3, "#d62728"), (0.5, "#f4a3a3"))):
    v = [100 * sel["%s | thr %s" % (p, thr)]["slot_accuracy"] for p in prompts]
    b = ax.bar(x + (k - 0.5) * w, v, w, color=col, label="threshold %.1f" % thr)
    for r, val in zip(b, v): ax.text(r.get_x() + r.get_width() / 2, val + 1, "%.1f" % val, ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(['"%s"' % p for p in prompts]); ax.set_ylabel("slot accuracy (%)"); ax.set_ylim(40, 100)
ax.set_title("SAM 3 text prompts (selection day, no tiling)"); ax.legend(loc="upper right"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("report/fig_prompts.png"); plt.close(fig)

# ---- fig 3: held-out day occupancy curves ----
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150, sharey=True)
for ax, day, lab in ((axs[0], "2012-10-11", "Rainy 2012-10-11"), (axs[1], "2012-11-08", "Cloudy 2012-11-08")):
    ty = json.load(open("outputs/heldout/%s_best/timeline.json" % day)); ts = json.load(open("outputs/sam3/exp3_heldout_%s/timeline.json" % day))
    ax.plot([100 * r["gt_rate"] for r in ty], lw=4, alpha=0.35, c="k", label="ground truth")
    ax.plot([100 * r["rate"] for r in ty], lw=1.2, c="#1f77b4", label="YOLO11x tiled")
    ax.plot([100 * r["rate"] for r in ts], lw=1.2, ls="--", c="#d62728", label="SAM 3 tiled")
    ax.set_title(lab); ax.set_xlabel("frame (5-min interval)"); ax.grid(alpha=0.3)
axs[0].set_ylabel("occupancy (%)"); axs[1].legend(loc="lower right")
fig.tight_layout(); fig.savefig("report/fig_heldout_curves.png"); plt.close(fig)
print("charts done")

# ---- qualitative panels (detectors) ----
from layout import Layout
from occupancy import OccupancyEstimator
import detector
base = json.load(open("configs/pklot_pucpr.json")); L = Layout.load(base["layout"]); est = OccupancyEstimator(L, 1.0, 0.3)
gt = json.load(open(base["gt"])); frames = open(base["video"]).read().split("\n")

def err_overlay(img, occ, g, title):
    v = img.copy(); ov = v.copy()
    cols = {"TP": (40, 40, 220), "TN": (60, 180, 75), "FN": (0, 215, 255), "FP": (255, 0, 255)}
    n = {k: 0 for k in cols}
    for j, s in enumerate(L.slots):
        y = g.get(str(s["id"])); p = int(occ[j])
        k = "TP" if y == 1 and p else "TN" if y == 0 and not p else "FN" if y == 1 else "FP"; n[k] += 1
        cv2.fillPoly(ov, [s["polygon"].astype(np.int32)], cols[k])
    v = cv2.addWeighted(ov, 0.45, v, 0.55, 0)
    for j, s in enumerate(L.slots):
        y = g.get(str(s["id"])); p = int(occ[j])
        if (y == 1) != bool(p): cv2.polylines(v, [s["polygon"].astype(np.int32)], True, (0, 215, 255) if y == 1 else (255, 0, 255), 3)
    cv2.rectangle(v, (0, 0), (v.shape[1], 40), (30, 30, 30), -1)
    cv2.putText(v, "%s   missed %d  false %d" % (title, n["FN"], n["FP"]), (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    return v

S = detector.Sam3Detector("car", 0.2)
i = 20; f = cv2.imread(frames[i])
S.tile = False; a = err_overlay(f, est.raw(S.detect(f))[0], gt[str(i)], "SAM 3 (whole frame)")
S.tile = True; b = err_overlay(f, est.raw(S.detect(f))[0], gt[str(i)], "SAM 3 + 2x2 tiles")
cv2.imwrite("report/fig_tiling.jpg", np.concatenate([a, b], 1), [cv2.IMWRITE_JPEG_QUALITY, 85])
ex = R["exp3b_tight"]["tight_exemplars"]; i = 0; f = cv2.imread(frames[i])
S.tile = False; S.exemplars = None; a = err_overlay(f, est.raw(S.detect(f))[0], gt[str(i)], "06:17, text prompt only")
S.exemplars = ex; bb = S.detect(f); b = err_overlay(f, est.raw(bb)[0], gt[str(i)], "06:17, + 3 exemplars from 12:58")
for x1, y1, x2, y2 in ex: cv2.rectangle(b, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 3)
cv2.imwrite("report/fig_exemplars.jpg", np.concatenate([a, b], 1), [cv2.IMWRITE_JPEG_QUALITY, 85])
S.exemplars = None; del S
import torch; torch.cuda.empty_cache()

# viewpoint: top-down Pexels frame, COCO YOLO vs DOTA OBB
VID = "data/videos/" + "p5587732" + ".mp4"
cap = cv2.VideoCapture(VID); ok, f = cap.read()
panels = []
for name, d in (("COCO YOLO11x (car/truck/bus)", detector.YoloDetector("yolo11x.pt", ["car", "truck", "bus"], 0.2, 1280)),
                ("YOLO11m-OBB (DOTA aerial)", detector.YoloObbDetector("yolo11m-obb.pt", conf=0.25, imgsz=1280))):
    b = d.detect(f); v = f.copy()
    for x1, y1, x2, y2, s in b: cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
    cv2.rectangle(v, (0, 0), (v.shape[1], 40), (30, 30, 30), -1)
    cv2.putText(v, "%s: %d vehicles" % (name, len(b)), (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    panels.append(v)
cv2.imwrite("report/fig_viewpoint.jpg", np.concatenate(panels, 1), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("panels done")
