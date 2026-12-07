"""Figures for the extensions (no dataset imagery): CNR-EXT multi-camera fusion results and the schematic map.
usage: python tools/make_ext_figures.py   -> report/fig_cnr_fusion.png, report/fig_cnr_map.png"""
import json, shutil
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

r = json.load(open("outputs/cnr/eval_yolo11x_tile.json"))
f = r["fusion"]; single_multi = 98.50                        # single-camera accuracy on multi-view slots (cnr_eval follow-up)
names = ["single\ncamera", "nearest\ncamera", "best camera\n(per slot)", "max\nscore", "mean\nscore", "majority\nvote"]
vals = [single_multi] + [100 * f[k]["test_multi_view_slots"] for k in ("nearest", "best_single", "max_score", "mean_score", "majority")]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), dpi=140)
b = ax[0].bar(names, vals, color=["#999"] + ["#6a9fd4"] * 4 + ["#d9653b"])
for x, v in zip(b, vals): ax[0].text(x.get_x() + x.get_width() / 2, v + 0.03, "%.2f" % v, ha="center", fontsize=8)
ax[0].set_ylim(98, 100); ax[0].set_ylabel("slot accuracy %  (20 test days)")
ax[0].set_title("CNR-EXT: slots seen by 2-4 cameras"); ax[0].tick_params(axis="x", labelsize=8)
n = r["by_n_views_majority"]; ks = sorted(n, key=int)
ax[1].plot([int(k) for k in ks], [100 * n[k]["majority"] for k in ks], "o-", color="#d9653b", label="majority vote")
ax[1].plot([int(k) for k in ks], [100 * n[k]["nearest"] for k in ks], "s--", color="#6a9fd4", label="nearest camera")
ax[1].set_xticks([1, 2, 3, 4]); ax[1].set_xlabel("cameras seeing the slot"); ax[1].set_ylim(98.5, 100)
ax[1].set_title("More views, fewer errors"); ax[1].grid(alpha=.3); ax[1].legend()
fig.tight_layout(); fig.savefig("report/fig_cnr_fusion.png")
shutil.copy("outputs/inspect/cnr_map_preview.png", "report/fig_cnr_map.png")
print("saved")
