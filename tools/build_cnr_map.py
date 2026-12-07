"""Schematic 2D map of the CNR-EXT lot (164 slots) for display and fusion bookkeeping.

A single flat-ground homography per camera does not fit these wide-angle views well (lens distortion: errors up to
~200 px at the image corners, see tools/fit_cnr_map.py), so the map is schematic: every row is a straight line of
equal-width slots (2.5 m; row A along the building is parallel parking, 6 m), and rows are aligned to each other
with what the cameras see near their optical axis, where distortion and perspective skew are smallest:
for each camera and each pair of adjacent rows, slots whose box centres are within CENTER_PX of the image centre
column are matched to the nearest slot of the other row by image x; the column shift (in slots) between the rows
is the median over all such matches and cameras. Writes configs/cnr_map.json (+ a preview image)."""
import csv, json
import numpy as np
import cv2

R = "data/cnrpark"; S = 1000 / 2592; CENTER_PX = 180
ROWS = {"A": (601, 618), "B": (184, 220), "C": (221, 259), "D": (262, 296), "E": (297, 331)}
ORDER = ["A", "B", "C", "D", "E"]                         # near (building side) -> far
Y = {"A": 0.0, "B": 9.0, "C": 19.0, "D": 25.5, "E": 32.0}   # schematic row positions (m): lane between B and C
W = {"A": 6.0, "B": 2.5, "C": 2.5, "D": 2.5, "E": 2.5}
row_of = {i: r for r, (a, b) in ROWS.items() for i in range(a, b + 1)}
cams = {}
for c in range(1, 10):
    cams[c] = {int(b["SlotId"]): ((float(b["X"]) + float(b["W"]) / 2) * S, (float(b["Y"]) + float(b["H"]) / 2) * S)
               for b in csv.DictReader(open(f"{R}/camera{c}.csv"))}

# position of a slot along its row in metres, relative to the row start: (id - first) * w ; ids increase to the LEFT
# in every camera image, so map x = -(position) to keep the map oriented like the camera views (left = higher id).
# Cameras 1, 2 and 9 look along the rows at a steep angle (image x is not a ground column there): not used for
# alignment. For each adjacent row pair a linear relation  far_index = a + b * near_position  is fitted, which also
# gives the far row's slot width 1/b (the rows do not all have the same slot pitch: B vs C differ by ~25 %).
ALIGN_CAMS = (3, 4, 5, 6, 7, 8)
shift = {"B": 0.0}
for near, far in (("B", "C"), ("C", "D"), ("D", "E"), ("B", "A")):
    P, Q = [], []
    for c in ALIGN_CAMS:
        pts = cams[c]
        a = {i: p for i, p in pts.items() if row_of[i] == near and abs(p[0] - 500) < CENTER_PX}
        b = {i: p for i, p in pts.items() if row_of[i] == far}
        if not a or len(b) < 2: continue
        js = sorted(b, key=lambda k: b[k][0]); xs = np.array([b[k][0] for k in js]); ks = np.array(js, float)
        for i, (xa, _) in a.items():
            if xs[0] <= xa <= xs[-1]:
                P.append((i - ROWS[near][0]) * W[near] + shift[near]); Q.append(float(np.interp(xa, xs, ks)) - ROWS[far][0])
    P, Q = np.array(P), np.array(Q)
    if len(P) >= 4 and np.ptp(P) > 10:
        bcoef, acoef = np.polyfit(P, Q, 1); W[far] = round(1.0 / bcoef, 3); shift[far] = -acoef * W[far]
        resid = Q - (acoef + bcoef * P)
        print("%s->%s: %d matches, slot width %.2f m, shift %.1f m, residual median %.2f slots" % (near, far, len(P), W[far], shift[far], np.median(np.abs(resid))))
    else:                                   # too few matches for a slope: keep the width, fit the offset only
        shift[far] = float(np.median(P - Q * W[far])) if len(P) else 0.0
        print("%s->%s: %d matches, width kept %.2f m, shift %.1f m" % (near, far, len(P), W[far], shift[far]))

slots = {}
for sid, r in row_of.items():
    pos = (sid - ROWS[r][0]) * W[r] + shift[r]
    slots[sid] = {"row": r, "x": -pos, "y": Y[r], "w": W[r], "d": 5.0 if r != "A" else 2.5}
xs = [s["x"] for s in slots.values()]; x0 = min(xs) - 4
for s in slots.values(): s["x"] = round(s["x"] - x0, 2)
seen = {sid: [c for c, pts in cams.items() if sid in pts] for sid in slots}
out = {"note": "schematic map, metres; x grows to the right as in the camera views; see tools/build_cnr_map.py",
       "slots": {str(k): dict(v, cameras=seen[k]) for k, v in sorted(slots.items())}, "row_shift_m": shift}
json.dump(out, open("configs/cnr_map.json", "w"), indent=1)

# preview: rectangles coloured by number of cameras that see the slot
PX = 12; Wm = max(s["x"] for s in slots.values()) + 8; Hm = 40
img = np.full((int(Hm * PX), int(Wm * PX), 3), 235, np.uint8)
col = {1: (90, 90, 230), 2: (80, 200, 240), 3: (90, 200, 90), 4: (200, 140, 60)}
for sid, s in slots.items():
    x1 = int((s["x"] - s["w"] / 2) * PX); x2 = int((s["x"] + s["w"] / 2) * PX)
    y1 = int((Hm - 4 - s["y"] - s["d"] / 2) * PX); y2 = int((Hm - 4 - s["y"] + s["d"] / 2) * PX)
    cv2.rectangle(img, (x1, y1), (x2, y2), col[min(len(seen[sid]), 4)], -1); cv2.rectangle(img, (x1, y1), (x2, y2), (60, 60, 60), 1)
    cv2.putText(img, str(sid), (x1 + 2, (y1 + y2) // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1)
for k, v in col.items():
    cv2.rectangle(img, (10 + 150 * (k - 1), 8), (30 + 150 * (k - 1), 24), v, -1)
    cv2.putText(img, "seen by %d%s cam" % (k, "+" if k == 4 else ""), (35 + 150 * (k - 1), 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
cv2.putText(img, "building / cameras", (10, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
# --- approximate camera positions (schematic) ---
# All cameras are mounted on the building beside row A, looking across the lot. Along-row position = map x of the
# slot seen at the image centre column (interpolated over the slots of the most-centred row); cameras 1 / 2 / 9 look
# obliquely along the rows from the two ends, so their position is placed at the end of the rows they look along.
# Viewing direction = towards the centroid of all slots the camera sees. Rough, for orientation only.
cam_pos = {}
for c, pts in cams.items():
    vis = [slots[i] for i in pts]
    cx = float(np.mean([s["x"] for s in vis])); cy = float(np.mean([s["y"] for s in vis]))
    mid = [i for i in pts if row_of[i] in ("B", "C", "D")]
    xs_img = np.array([pts[i][0] for i in mid]); xs_map = np.array([slots[i]["x"] for i in mid])
    o = np.argsort(xs_img)
    x_axis = float(np.interp(500, xs_img[o], xs_map[o])) if c in ALIGN_CAMS else None
    if x_axis is None:                         # oblique cameras: sit at the near end of what they see
        x_axis = min(s["x"] for s in vis) - 3 if c in (1, 2) else max(s["x"] for s in vis) + 3
    cam_pos[c] = {"x": round(x_axis, 2), "y": -5.0, "look_at": [round(cx, 2), round(cy, 2)]}
out["cameras_approx"] = cam_pos; json.dump(out, open("configs/cnr_map.json", "w"), indent=1)
img = cv2.copyMakeBorder(img, 0, int(7 * PX), 0, 0, cv2.BORDER_CONSTANT, value=(235, 235, 235))
to_px = lambda x, y: (int(x * PX), int((Hm - 4 - y) * PX))
for c, p in cam_pos.items():
    a = to_px(p["x"], p["y"]); b = to_px(*p["look_at"])
    v = np.array(b, float) - a; v = v / (np.linalg.norm(v) + 1e-9) * 45
    cv2.arrowedLine(img, a, (int(a[0] + v[0]), int(a[1] + v[1])), (40, 40, 200), 2, tipLength=0.3)
    cv2.circle(img, a, 9, (40, 40, 200), -1); cv2.putText(img, str(c), (a[0] - 5, a[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
cv2.putText(img, "red = approximate camera positions (on the building) and viewing directions", (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 200), 1)
cv2.imwrite("outputs/inspect/cnr_map_preview.png", img)
print("slots", len(slots), "-> configs/cnr_map.json, outputs/inspect/cnr_map_preview.png")
