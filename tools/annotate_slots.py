"""One-off slot annotation for a fixed camera (e.g. your own campus scooter-lot video).

python tools/annotate_slots.py VIDEO_OR_IMAGE OUT_JSON [--frame 0]

Mouse/keys in the window:
  left click      add a corner of the current slot (4 clicks = one slot; the slot closes automatically)
  r               "row" mode: click the 4 corners of a whole row, then type the number of slots in the console;
                  the row is split into equal slots along its first edge (fast for long painted rows)
  h               homography mode: click 4 ground points (e.g. corners of a known rectangle), then type their
                  2D-map coordinates in the console as  X1,Y1 X2,Y2 X3,Y3 X4,Y4  (e.g. in decimetres)
  u               undo last slot          s  save          q  quit (asks to save)
"""
import sys, json, argparse, cv2, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--frame", type=int, default=0)
a = ap.parse_args()
if a.src.lower().endswith((".jpg", ".png", ".jpeg")):
    img = cv2.imread(a.src)
else:
    cap = cv2.VideoCapture(a.src); cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame); ok, img = cap.read()
H, W = img.shape[:2]
slots, cur, mode, homo = [], [], "slot", None
try:
    old = json.load(open(a.out)); slots = [s["polygon"] for s in old["slots"]]; homo = old.get("homography")
    print("loaded", len(slots), "slots from", a.out)
except Exception:
    pass


def split_row(q, n):
    q = np.float32(q); out = []
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        p0 = q[0] + (q[1] - q[0]) * t0; p1 = q[0] + (q[1] - q[0]) * t1
        p3 = q[3] + (q[2] - q[3]) * t0; p2 = q[3] + (q[2] - q[3]) * t1
        out.append([p0.tolist(), p1.tolist(), p2.tolist(), p3.tolist()])
    return out


def on_mouse(ev, x, y, *_):
    global cur, mode, homo
    if ev != cv2.EVENT_LBUTTONDOWN:
        return
    cur.append([float(x), float(y)])
    if len(cur) == 4:
        if mode == "slot":
            slots.append(cur)
        elif mode == "row":
            n = int(input("number of slots in this row: "))
            slots.extend(split_row(cur, n))
        elif mode == "homo":
            txt = input("map coordinates X1,Y1 X2,Y2 X3,Y3 X4,Y4: ")
            mp = [[float(v) for v in t.split(",")] for t in txt.split()]
            xs = [p[0] for p in mp]; ys = [p[1] for p in mp]
            homo = {"image_points": cur, "map_points": mp, "map_size": [max(xs) - min(xs), max(ys) - min(ys)]}
            print("homography set")
        cur = []; mode = "slot"


def save():
    data = {"image_size": [W, H], "source": a.src,
            "slots": [{"id": i + 1, "polygon": [[round(x, 1), round(y, 1)] for x, y in p]} for i, p in enumerate(slots)]}
    if homo:
        data["homography"] = homo
    json.dump(data, open(a.out, "w"), indent=1); print("saved", len(slots), "slots ->", a.out)


cv2.namedWindow("annotate", cv2.WINDOW_NORMAL); cv2.setMouseCallback("annotate", on_mouse)
while True:
    v = img.copy()
    for i, p in enumerate(slots):
        cv2.polylines(v, [np.int32(p)], True, (0, 255, 255), 1)
        c = np.mean(p, 0).astype(int); cv2.putText(v, str(i + 1), tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    if homo:
        cv2.polylines(v, [np.int32(homo["image_points"])], True, (255, 0, 255), 2)
    for q in cur:
        cv2.circle(v, (int(q[0]), int(q[1])), 3, (0, 0, 255), -1)
    cv2.putText(v, "mode: %s  slots: %d  [r]ow [h]omography [u]ndo [s]ave [q]uit" % (mode, len(slots)), (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("annotate", v)
    k = cv2.waitKey(30) & 0xFF
    if k == ord("r"): mode, cur = "row", []
    elif k == ord("h"): mode, cur = "homo", []
    elif k == ord("u") and slots: slots.pop()
    elif k == ord("s"): save()
    elif k == ord("q"):
        if input("save before quit? [y/n] ").lower().startswith("y"): save()
        break
cv2.destroyAllWindows()
