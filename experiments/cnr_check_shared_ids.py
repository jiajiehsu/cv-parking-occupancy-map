"""Check that one slot id = one physical slot across cameras: for slots seen by 3+ cameras, crop the slot box from
every camera within the same 30-min bin and put the crops side by side; also count how often the dataset's own
labels for the same id agree across cameras in the same bin."""
import csv, glob, collections, cv2
import numpy as np
R = "data/cnrpark"; S = 1000 / 2592
W = {"S": "SUNNY", "O": "OVERCAST", "R": "RAINY"}
boxes = {c: {int(r["SlotId"]): [float(r[k]) * S for k in ("X", "Y", "W", "H")] for r in csv.DictReader(open(f"{R}/camera{c}.csv"))} for c in range(1, 10)}
rows = [r for r in csv.DictReader(open(f"{R}/CNRPark+EXT.csv")) if r["image_url"].startswith("CNR-EXT")]
def binkey(dt):
    d, hm = dt.split("_"); h, m = map(int, hm.split(".")); return d, (h * 60 + m) // 30
lab = collections.defaultdict(dict); frame = {}
for r in rows:
    k = binkey(r["datetime"]); lab[k + (int(r["slot_id"]),)][int(r["camera"])] = int(r["occupancy"])
    frame[(int(r["camera"]), k)] = (r["datetime"], r["weather"])
multi = {k: v for k, v in lab.items() if len(v) >= 2}
agree = sum(len(set(v.values())) == 1 for v in multi.values())
print("slot-bins seen by 2+ cameras:", len(multi), " labels identical across cameras: %.1f%%" % (100 * agree / len(multi)))
# visual check: day 2015-11-27 13:00 bin, slots seen by 3+ cameras, mixed occupancy
day, b = "2015-11-27", 26
cands = [k for k, v in multi.items() if k[0] == day and k[1] == b and len(v) >= 3][:10]
strips = []
for k in cands:
    sid = k[2]; crops = []
    for c in sorted(lab[k]):
        dt, w = frame[(c, k[:2])]; d, hm = dt.split("_")
        im = cv2.imread(f"{R}/FULL_IMAGE_1000x750/{W[w]}/{d}/camera{c}/{d}_{hm.replace('.', '')}.jpg")
        x, y, ww, hh = map(int, boxes[c][sid]); p = int(ww * 0.6)
        crop = im[max(0, y - p):y + hh + p, max(0, x - p):x + ww + p].copy()
        crop = cv2.resize(crop, (150, 150)); cv2.rectangle(crop, (int(150 * p / (ww + 2 * p)),) * 2, (150 - int(150 * p / (ww + 2 * p)),) * 2, (0, 255, 255), 1)
        cv2.putText(crop, "cam%d %s" % (c, "busy" if lab[k][c] else "free"), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)
        crops.append(crop)
    while len(crops) < 4: crops.append(np.full((150, 150, 3), 255, np.uint8))
    head = np.full((150, 70, 3), 255, np.uint8); cv2.putText(head, str(sid), (5, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    strips.append(np.concatenate([head] + crops[:4], 1))
cv2.imwrite("outputs/inspect/cnr_same_slot_check.jpg", np.concatenate(strips, 0))
print("slots shown:", [k[2] for k in cands])
