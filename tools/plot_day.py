"""Daily occupancy curve: predicted vs ground truth (PKLot run). usage: plot_day.py OUT_DIR TITLE"""
import sys, json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d, title = sys.argv[1], sys.argv[2]
t = json.load(open(os.path.join(d, "timeline.json")))
frames = open(json.load(open(os.path.join(d, "..", "..", "configs", "pklot_pucpr.json")))["video"]).read().split("\n") if False else None
x = list(range(len(t)))
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
ax.plot(x, [100 * r["gt_rate"] for r in t], lw=3, alpha=0.5, label="ground truth")
ax.plot(x, [100 * r["rate"] for r in t], lw=1.3, label="predicted")
ax.set_ylim(0, 105); ax.set_ylabel("occupancy %"); ax.set_xlabel("time-lapse frame (5-min interval)")
ax.set_title(title); ax.grid(alpha=0.3); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(d, "occupancy_curve.png")); print("saved")
