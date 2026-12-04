"""Automatic slot extraction for a top-down view with painted separator lines (e.g. Pexels 5587732).

Painted separators are short, bright, thin horizontal segments. We take the temporal median of sampled frames
(removes moving cars), keep bright low-saturation pixels, keep only horizontal strokes (morphological opening),
group the segments into half-columns by their x-extent, and turn consecutive separators of one half-column into
slot rectangles. Writes a layout JSON (image coordinates; homography = identity-like scaling since the view is
already top-down) and a preview image to check by eye. Use tools/annotate_slots.py to fix any slot by hand.

usage: auto_slots_topdown.py VIDEO OUT_JSON [--pitch-min 14 --pitch-max 32]
"""
import sys, json, argparse, cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--pitch-min", type=float, default=14); ap.add_argument("--pitch-max", type=float, default=32)
ap.add_argument("--seg-min", type=int, default=70); ap.add_argument("--seg-max", type=int, default=125)
ap.add_argument("--split", type=int, default=2, help="slots per separator line (2 = double row, line spans both halves)")
a = ap.parse_args()

cap = cv2.VideoCapture(a.video); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fr = []
for i in np.linspace(0, n - 1, 25).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
    if ok: fr.append(f)
med = np.median(np.stack(fr), 0).astype(np.uint8)
H, W = med.shape[:2]
hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
V = hsv[..., 2]
tophat = cv2.morphologyEx(V, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))  # thin bright rows
thin = ((tophat > 35) & (hsv[..., 1] < 90)).astype(np.uint8) * 255
horiz = cv2.morphologyEx(thin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (12, 1)))
horiz = cv2.morphologyEx(horiz, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))  # bridge small gaps
cv2.imwrite(a.out.replace(".json", "_lines.png"), horiz)
nlab, lab, st, cen = cv2.connectedComponentsWithStats(horiz)
segs = [(x, y + h / 2, x + w) for (x, y, w, h, ar) in st[1:] if a.seg_min <= w <= a.seg_max and h <= 5]
print("horizontal segments:", len(segs))

# group segments into columns by x-centre (1-D clustering)
segs.sort(key=lambda s: (s[0] + s[2]) / 2)
cols = []
for s in segs:
    cx = (s[0] + s[2]) / 2
    if cols and cx - np.median([(q[0] + q[2]) / 2 for q in cols[-1]]) < 25:
        cols[-1].append(s)
    else:
        cols.append([s])
cols = [c for c in cols if len(c) >= 4]
slots = []
for c in cols:
    x1 = float(np.percentile([q[0] for q in c], 20)); x2 = float(np.percentile([q[2] for q in c], 80))
    ylo, yhi = min(q[1] for q in c) - 40, max(q[1] for q in c) + 40
    prof = horiz[:, int(x1):int(x2)].astype(np.float32).mean(1) / 255.0
    prof = np.convolve(prof, [0.25, 0.5, 0.25], "same")
    peaks = [y for y in range(max(1, int(ylo)), min(H - 1, int(yhi))) if prof[y] >= 0.30 and prof[y] >= prof[y - 1] and prof[y] >= prof[y + 1]]
    ys = []
    for y in peaks:                     # non-maximum suppression within 6 px
        if ys and y - ys[-1] < 6:
            if prof[y] > prof[ys[-1]]: ys[-1] = y
        else:
            ys.append(y)
    dys = np.diff(ys)
    good = dys[(dys >= a.pitch_min) & (dys <= a.pitch_max)]
    if not len(good): continue
    pitch = float(np.median(good))
    for y0, y1 in zip(ys[:-1], ys[1:]):
        d = y1 - y0; k = int(round(d / pitch))
        if k < 1 or k > 3 or abs(d - k * pitch) > 0.3 * pitch:
            continue
        for jj in range(k):
            ya, yb = y0 + jj * d / k, y0 + (jj + 1) * d / k
            for m in range(a.split):
                xa, xb = x1 + m * (x2 - x1) / a.split, x1 + (m + 1) * (x2 - x1) / a.split
                slots.append([[xa, ya], [xb, ya], [xb, yb], [xa, yb]])
# drop slots lying on bright beige islands / sidewalks (no parking there)
def island(pg):
    xa, ya = int(pg[0][0]), int(pg[0][1]); xb, yb = int(pg[2][0]), int(pg[2][1])
    r = hsv[ya:yb, xa:xb]
    if r.size == 0: return True
    beige = (r[..., 0] >= 8) & (r[..., 0] <= 30) & (r[..., 1] >= 25) & (r[..., 2] >= 150)
    return beige.mean() > 0.35
nb = len(slots); slots = [pg for pg in slots if not island(pg)]
print("dropped island slots:", nb - len(slots))
# order: left-to-right columns, top-to-bottom
slots.sort(key=lambda p: (round(p[0][0] / 25), p[0][1]))
layout = {"image_size": [W, H], "source": a.video,
          "slots": [{"id": i + 1, "polygon": [[round(x, 1), round(y, 1)] for x, y in p]} for i, p in enumerate(slots)],
          "homography": {"image_points": [[0, 0], [W, 0], [W, H], [0, H]], "map_points": [[0, 0], [W, 0], [W, H], [0, H]],
                         "map_size": [W, H], "note": "top-down video: identity mapping; replace for oblique cameras"}}
json.dump(layout, open(a.out, "w"), indent=1)
prev = med.copy()
for p in slots:
    cv2.polylines(prev, [np.int32(p)], True, (0, 255, 255), 1)
cv2.imwrite(a.out.replace(".json", "_preview.png"), prev)
cv2.imwrite(a.out.replace(".json", "_median.png"), med)
print("columns", len(cols), "slots", len(slots))
