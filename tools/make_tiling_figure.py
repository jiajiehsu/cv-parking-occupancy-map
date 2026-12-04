"""Method figure for tiling: report/fig_tiling_method.png
(a) frame with the 4 overlapping tiles, (b) one far car as the model sees it with / without tiling."""
import json, cv2
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
base = json.load(open("configs/pklot_pucpr.json"))
f = cv2.imread(open(base["video"]).read().split("\n")[80]); H, W = f.shape[:2]
th, tw = int(H * 0.6), int(W * 0.6)
tiles = [(x0, y0) for y0 in (0, H - th) for x0 in (0, W - tw)]
names = ["top-left", "top-right", "bottom-left", "bottom-right"]
cols = ["#e41a1c", "#377eb8", "#4daf4a", "#ff7f00"]
fig = plt.figure(figsize=(13, 5.2), dpi=150)
ax = fig.add_axes([0.01, 0.04, 0.55, 0.86]); ax.imshow(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); ax.axis("off")
for (x0, y0), n, c, k in zip(tiles, names, cols, range(4)):
    o = 4 * k
    ax.add_patch(Rectangle((x0 + o, y0 + o), tw - 2 * o, th - 2 * o, fill=False, ec=c, lw=2.5))
    ax.text(x0 + 10 + (tw - 260 if x0 else 0), y0 + (30 if y0 == 0 else th - 14), "%s %d×%d" % (n, tw, th), color="white", fontsize=9,
            bbox=dict(fc=c, ec="none", alpha=0.85, pad=2))
ax.add_patch(Rectangle((W - tw, H - th), 2 * tw - W, 2 * th - H, fc="white", alpha=0.18, ec="none"))
ax.set_title("(a) 4 overlapping tiles (60% of width/height, 20% overlap) + the full frame = 5 passes", fontsize=11)
car = (880, 182, 915, 219)            # far-row car (exemplar 1)
cx, cy = (car[0] + car[2]) // 2, (car[1] + car[3]) // 2
crop = f[cy - 40:cy + 40, cx - 60:cx + 60]
for i, (scale, lab) in enumerate(((1008 / W, "whole frame → model input\ncar ≈ %d px wide" % round(35 * 1008 / W)),
                                  (1008 / tw, "one tile → model input\ncar ≈ %d px wide" % round(35 * 1008 / tw)))):
    small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    a = fig.add_axes([0.6 + 0.2 * i, 0.22, 0.18, 0.6]); a.imshow(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), interpolation="nearest")
    a.set_xticks([]); a.set_yticks([]); a.set_title(lab, fontsize=10)
fig.text(0.79, 0.90, "(b) a far-row car (35 px in the 1280×720 frame)", ha="center", fontsize=11)
fig.text(0.79, 0.08, "Pixels the model gets per car: ×1.67 with tiling\n(SAM 3 input ≈ 1008 px; YOLO uses imgsz 1920)", ha="center", fontsize=9.5)
fig.savefig("report/fig_tiling_method.png"); print("saved")
