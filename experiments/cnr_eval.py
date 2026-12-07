"""CNR-EXT: per-camera slot occupancy from cached detections, then multi-camera fusion on the shared slot ids.

usage: python experiments/cnr_eval.py [--det yolo11x_tile]
Protocol (pre-registered): thresholds are chosen on the SELECTION days only (one sunny, one overcast, one rainy day),
then everything is run unchanged on the other 20 TEST days. Accuracy is reported on the test days.

Single camera: each slot patch box (given by the dataset) is matched to detections; every detection is assigned to
the slot it covers most (one car cannot occupy two slots); score(slot) = max over its detections of
cover(box ∩ slot box / slot box) * detection confidence; occupied if score >= tau.
Fusion: frames are grouped per day into 30-min bins (one frame per camera per bin); for each slot seen by several
cameras in a bin, decisions are combined by
  - best_single : the one camera that was most accurate for this slot on the selection days
  - nearest     : the camera with the largest patch box (closest view)
  - majority    : majority vote of camera decisions (tie -> higher mean score)
  - max_score   : occupied if the highest camera score >= tau_max (one clear view is enough)
  - mean_score  : occupied if the mean camera score >= tau_mean
Fused ground truth = majority of the per-camera labels of that slot in the bin (ties dropped; the disagreement rate
between cameras' labels is reported, because a car can arrive / leave between two cameras' frames)."""
import csv, json, argparse, collections
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--det", default="yolo11x_tile"); a = ap.parse_args()
SEL_DAYS = {"2015-11-12", "2015-11-16", "2015-11-21"}          # sunny, overcast, rainy
S = 1000 / 2592
boxes = {c: {int(r["SlotId"]): np.array([float(r["X"]), float(r["Y"]), float(r["X"]) + float(r["W"]), float(r["Y"]) + float(r["H"])]) * S
             for r in csv.DictReader(open(f"data/cnrpark/camera{c}.csv"))} for c in range(1, 10)}
gt = {}
for r in csv.DictReader(open("data/cnrpark/CNRPark+EXT.csv")):
    if r["image_url"].startswith("CNR-EXT"):
        gt[(int(r["camera"]), r["datetime"], int(r["slot_id"]))] = int(r["occupancy"])
dets = {}
for l in open(f"outputs/cnr/dets_{a.det}.jsonl", encoding="utf-8"):
    d = json.loads(l); dets[(d["camera"], d["datetime"])] = (d["weather"], np.array(d["boxes"]).reshape(-1, 5))

def slot_scores(cam, B):
    ids = sorted(boxes[cam]); S_ = np.array([boxes[cam][i] for i in ids]); area = (S_[:, 2] - S_[:, 0]) * (S_[:, 3] - S_[:, 1])
    sc = np.zeros(len(ids))
    if len(B):
        ix = np.clip(np.minimum(B[:, None, 2], S_[None, :, 2]) - np.maximum(B[:, None, 0], S_[None, :, 0]), 0, None)
        iy = np.clip(np.minimum(B[:, None, 3], S_[None, :, 3]) - np.maximum(B[:, None, 1], S_[None, :, 1]), 0, None)
        cover = ix * iy / area[None, :]                                  # (n_det, n_slot)
        best = cover.argmax(1)                                            # each detection -> one slot
        for k, j in enumerate(best):
            if cover[k, j] > 0:
                sc[j] = max(sc[j], cover[k, j] * B[k, 4])
    return dict(zip(ids, sc))

rows = []                                        # (cam, dt, day, weather, slot, score, label)
for (cam, dt), (w, B) in dets.items():
    for sid, s in slot_scores(cam, B).items():
        if (cam, dt, sid) in gt:
            rows.append((cam, dt, dt.split("_")[0], w, sid, s, gt[(cam, dt, sid)]))
print("camera-slot observations with labels:", len(rows), "| frames:", len(dets))
sel = [r for r in rows if r[2] in SEL_DAYS]; test = [r for r in rows if r[2] not in SEL_DAYS]

def acc(rs, tau): return np.mean([(r[5] >= tau) == r[6] for r in rs]) if rs else float("nan")
taus = np.round(np.arange(0.0, 0.9, 0.01), 3)
tau = float(max(taus, key=lambda t: acc(sel, t)))
R = {"det": a.det, "selection_days": sorted(SEL_DAYS), "tau_single": tau}
R["single_camera"] = {"selection": round(acc(sel, tau), 4), "test": round(acc(test, tau), 4),
                      "per_camera_test": {c: round(acc([r for r in test if r[0] == c], tau), 4) for c in range(1, 10)},
                      "per_weather_test": {w: round(acc([r for r in test if r[3] == w], tau), 4) for w in "SOR"}}
print("single camera: tau %.3f  selection %.4f  test %.4f" % (tau, R["single_camera"]["selection"], R["single_camera"]["test"]))

# ---- fusion ----
def binkey(dt):
    day, hm = dt.split("_"); h, m = map(int, hm.split(".")); return day, (h * 60 + m) // 30
obs = collections.defaultdict(dict)              # (day, bin, slot) -> {cam: (score, label)}
wthr = {}
for cam, dt, day, w, sid, s, y in rows:
    k = binkey(dt) + (sid,); obs[k][cam] = (s, y); wthr[k[:2]] = w
size = {c: {i: (b[2] - b[0]) for i, b in boxes[c].items()} for c in boxes}
# per-slot best camera on the selection days
cam_slot_acc = collections.defaultdict(list)
for cam, dt, day, w, sid, s, y in sel:
    cam_slot_acc[(sid, cam)].append((s >= tau) == y)
def best_cam(sid, cams):
    return max(cams, key=lambda c: (np.mean(cam_slot_acc[(sid, c)]) if cam_slot_acc[(sid, c)] else 0, size[c][sid]))

def fused(views, method, t):
    cams = sorted(views); sc = np.array([views[c][0] for c in cams])
    if method == "best_single": return views[best_cam(sid_cur, cams)][0] >= t
    if method == "nearest": return views[max(cams, key=lambda c: size[c][sid_cur])][0] >= t
    if method == "majority":
        v = (sc >= t).sum()
        return v * 2 > len(sc) or (v * 2 == len(sc) and sc.mean() >= t)
    if method == "max_score": return sc.max() >= t
    if method == "mean_score": return sc.mean() >= t
items = []
disagree = n_multi = 0
for k, views in obs.items():
    labels = [y for s, y in views.values()]
    if len(views) >= 2:
        n_multi += 1; disagree += len(set(labels)) > 1
    yes = sum(labels)
    if yes * 2 == len(labels): continue                      # tie in the ground truth: dropped
    items.append((k, views, int(yes * 2 > len(labels))))
R["fusion_gt"] = {"slot_bins": len(items), "multi_view_slot_bins": n_multi, "label_disagreement_rate": round(disagree / max(n_multi, 1), 4)}
print("fusion items %d, multi-view %d, cameras' labels disagree in %.1f%% of multi-view slot-bins" % (len(items), n_multi, 100 * disagree / max(n_multi, 1)))

def facc(subset, method, t):
    global sid_cur
    ok = []
    for (day, b, sid), views, y in subset:
        sid_cur = sid; ok.append(fused(views, method, t) == y)
    return float(np.mean(ok)) if ok else float("nan")
fsel = [i for i in items if i[0][0] in SEL_DAYS]; ftest = [i for i in items if i[0][0] not in SEL_DAYS]
multi = lambda L: [i for i in L if len(i[1]) >= 2]
R["fusion"] = {}
for m in ("best_single", "nearest", "majority", "max_score", "mean_score"):
    t = tau if m in ("best_single", "nearest", "majority") else float(max(taus, key=lambda x: facc(multi(fsel), m, x)))
    R["fusion"][m] = {"tau": t, "test_all_slots": round(facc(ftest, m, t), 4), "test_multi_view_slots": round(facc(multi(ftest), m, t), 4),
                      "test_by_weather_multi": {w: round(facc([i for i in multi(ftest) if wthr[i[0][:2]] == w], m, t), 4) for w in "SOR"}}
    print("%-12s tau %.3f  test all %.4f  multi-view %.4f  %s" % (m, t, R["fusion"][m]["test_all_slots"], R["fusion"][m]["test_multi_view_slots"], R["fusion"][m]["test_by_weather_multi"]))
# by number of cameras seeing the slot
R["by_n_views_majority"] = {}
for n in (1, 2, 3, 4):
    sub = [i for i in ftest if len(i[1]) == n]
    if sub: R["by_n_views_majority"][n] = {"n": len(sub), "nearest": round(facc(sub, "nearest", tau), 4), "majority": round(facc(sub, "majority", tau), 4)}
print("by number of views:", R["by_n_views_majority"])
json.dump(R, open(f"outputs/cnr/eval_{a.det}.json", "w"), indent=1)
