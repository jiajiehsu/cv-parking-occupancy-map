"""Fit the image->2D-map homography from the slot polygons themselves (no surveyed points needed).

Assumes the painted slots form straight rows of equal-width rectangles on a flat ground plane. Each row is given
as (first_id, last_id, first_column, y_top_m, depth_m); slot k of the row is the rectangle
x in [(first_column + k) * width, +width], y in [y_top, y_top + depth] (metres). All slot corners are matched to
these rectangles and one homography is fitted with RANSAC; the reprojection error is printed as a sanity check.

usage: fit_homography_grid.py LAYOUT_JSON ROWS_JSON [--slot-width 2.5 --px-per-m 20]
ROWS_JSON: [[1,22,0,0,5], [23,44,0,11,5], ...]
"""
import json, argparse, numpy as np, cv2

ap = argparse.ArgumentParser(); ap.add_argument("layout"); ap.add_argument("rows")
ap.add_argument("--slot-width", type=float, default=2.5); ap.add_argument("--px-per-m", type=float, default=20)
a = ap.parse_args()
L = json.load(open(a.layout)); rows = json.loads(a.rows)
poly = {s["id"]: np.float32(s["polygon"]) for s in L["slots"]}


def corners(p):
    """Return image corners ordered top-left, top-right, bottom-right, bottom-left (by image y, then x)."""
    p = p[np.argsort(p[:, 1])]
    top = p[:2][np.argsort(p[:2, 0])]; bot = p[2:][np.argsort(p[2:, 0])]
    return np.float32([top[0], top[1], bot[1], bot[0]])


src, dst = [], []
for first, last, col0, ytop, depth in rows:
    for k, sid in enumerate(range(first, last + 1)):
        if sid not in poly or len(poly[sid]) != 4:
            continue
        x0 = (col0 + k) * a.slot_width; x1 = x0 + a.slot_width
        src += list(corners(poly[sid])); dst += [[x0, ytop], [x1, ytop], [x1, ytop + depth], [x0, ytop + depth]]
src = np.float32(src); dst = np.float32(dst) * a.px_per_m
H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 0.6 * a.px_per_m)
proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
err = np.linalg.norm(proj - dst, axis=1) / a.px_per_m
print("corners", len(src), "inliers", int(inl.sum()), "reprojection error m: median %.2f  p90 %.2f" % (np.median(err), np.percentile(err, 90)))
# store as 4-point form (what Layout expects): image corners of the lot's bounding rectangle on the map
m = dst.reshape(-1, 2); lo, hi = m.min(0), m.max(0)
mp = np.float32([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
ip = cv2.perspectiveTransform(mp.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
L["homography"] = {"image_points": ip.round(2).tolist(), "map_points": mp.round(2).tolist(),
                   "map_size": [float(hi[0] - lo[0]), float(hi[1] - lo[1])], "px_per_m": a.px_per_m,
                   "fit": {"rows": rows, "slot_width_m": a.slot_width, "median_err_m": round(float(np.median(err)), 3)}}
json.dump(L, open(a.layout, "w"), indent=1)
# schematic map: ideal rectangles per slot (used by MapRenderer when present, instead of the projected hand-drawn polygons)
grid = {}
for first, last, col0, ytop, depth in rows:
    for k, sid in enumerate(range(first, last + 1)):
        x0 = (col0 + k) * a.slot_width
        grid[str(sid)] = (np.float32([[x0, ytop], [x0 + a.slot_width, ytop], [x0 + a.slot_width, ytop + depth], [x0, ytop + depth]]) * a.px_per_m).round(1).tolist()
L["homography"]["grid_rects"] = grid
json.dump(L, open(a.layout, "w"), indent=1)
print("homography written to", a.layout)
