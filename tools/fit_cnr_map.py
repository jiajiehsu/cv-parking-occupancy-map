"""Build a schematic 2D map of the CNR-EXT lot (164 slots, 9 cameras) without any survey or satellite image.

Rows (from the shared slot ids, checked by eye on the camera views):
  A 601-618 (along the building, nearest the cameras)   B 184-220   C 221-259   D 262-296   E 297-331
Model: every row is a straight line of equal-width slots on a flat ground plane, in metres:
  slot k of row r  ->  (x0_r + (k - k0_r) * w_r , y_r)         (k0_r = first id of the row)
Unknowns (row offset x0, row position y, slot width w; row B fixed as the reference: x0=0, y=0, w=2.5 m) are
found by minimising, over all 9 cameras at once, the image reprojection error of one homography per camera
(each camera sees 6-60 slot centres). Writes configs/cnr_map.json: map coordinates of all slots and, per camera,
the fitted image->map homography (1000x750 images) and its reprojection error."""
import csv, json, sys
import numpy as np
import cv2
from scipy.optimize import least_squares

R = "data/cnrpark"; S = 1000 / 2592          # box coordinates are given for 2592x1944 images
ROWS = {"A": (601, 618), "B": (184, 220), "C": (221, 259), "D": (262, 296), "E": (297, 331)}
row_of = {i: r for r, (a, b) in ROWS.items() for i in range(a, b + 1)}
cams = {}
for c in range(1, 10):
    pts = {}
    for b in csv.DictReader(open(f"{R}/camera{c}.csv")):
        x, y, w, h = (float(b[k]) * S for k in ("X", "Y", "W", "H"))
        pts[int(b["SlotId"])] = (x + w / 2, y + h / 2)
    cams[c] = pts

FREE = ["A", "C", "D", "E"]                     # rows with unknown offset / position / width (B is the reference)
def unpack(p):
    g = {"B": (0.0, 0.0, 2.5)}
    for i, r in enumerate(FREE):
        g[r] = tuple(p[3 * i:3 * i + 3])
    return g

def map_xy(sid, g):
    r = row_of[sid]; x0, y, w = g[r]
    return np.array([x0 + (sid - ROWS[r][0]) * w, y])

def residuals(p, ret=False):
    g = unpack(p); res = []; Hs = {}
    for c, pts in cams.items():
        ids = sorted(pts)
        img = np.float32([pts[i] for i in ids]); mp = np.float32([map_xy(i, g) for i in ids])
        H, _ = cv2.findHomography(mp, img, 0)      # map -> image, plain least squares on all points
        proj = cv2.perspectiveTransform(mp[None], H)[0]
        res.append((proj - img).ravel()); Hs[c] = H
    return (np.concatenate(res), Hs) if ret else np.concatenate(res)

# initial guess: rows ~ parallel, increasing ids run the same way in every camera; depths from a typical layout
p0 = np.array([0, 8, 5.0,   0, -8, 2.5,   0, -14, 2.5,   0, -20, 2.5], float)
best = None
for oA in (-10, 0, 10, 20):
    for oC in (-20, -10, 0, 10):
        for oD in (-20, -10, 0, 10):
            p = p0.copy(); p[0], p[3], p[6], p[9] = oA, oC, oD, oD
            sol = least_squares(residuals, p, loss="soft_l1", f_scale=5.0, max_nfev=4000)
            cost = np.median(np.abs(sol.fun))
            if best is None or cost < best[0]:
                best = (cost, sol)
cost, sol = best
r, Hs = residuals(sol.x, ret=True)
g = unpack(sol.x)
print("row params (x0 m, y m, slot width m):")
for k in "ABCDE":
    print("  %s ids %d-%d  x0 %7.2f  y %7.2f  w %5.2f" % ((k,) + ROWS[k] + tuple(g[k])))
out = {"rows": {k: {"ids": ROWS[k], "x0": g[k][0], "y": g[k][1], "w": g[k][2]} for k in ROWS},
       "slots": {}, "cameras": {}}
for sid in sorted(row_of):
    out["slots"][str(sid)] = map_xy(sid, g).round(3).tolist()
off = 0
for c, pts in cams.items():
    n = len(pts); e = np.hypot(*r[off:off + 2 * n].reshape(-1, 2).T); off += 2 * n
    out["cameras"][str(c)] = {"map_to_image": Hs[c].tolist(), "image_to_map": np.linalg.inv(Hs[c]).tolist(),
                              "n_slots": n, "reproj_px_median": round(float(np.median(e)), 2), "reproj_px_max": round(float(e.max()), 2)}
    print("camera %d: %2d slots, reprojection median %.1f px, max %.1f px" % (c, n, np.median(e), e.max()))
json.dump(out, open("configs/cnr_map.json", "w"), indent=1)
print("written configs/cnr_map.json")
