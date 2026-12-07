"""Gate counter: vehicles crossing a counting line at a parking barrier (AGH Parking Database clips).

usage: python experiments/gate_count.py data/agh/src1.avi [--line 250] [--out outputs/gate] [--video]
Pipeline: YOLO11 detection (car/truck/bus/motorcycle) + ByteTrack -> each track's ground-contact point
(bottom-centre of its box) -> signed distance to a horizontal counting line along the barrier, with a hysteresis
margin: a track counts once when it goes from > +margin on one side to > margin on the other side.
Direction convention for this camera (it stands inside the lot, looking out at the street):
  moving DOWN in the image (towards the camera)  = IN  (entering the lot)
  moving UP   in the image (away from the camera) = OUT (leaving the lot)
With --plates, every track's licence plate is read (src/plates.py) and attached to its IN/OUT event.
Writes <out>/<clip>.json (events + counts) and, with --video, an annotated mp4."""
import sys, os, json, argparse, collections
import cv2
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("clips", nargs="+"); ap.add_argument("--line", type=float, default=-1)
ap.add_argument("--margin", type=float, default=75); ap.add_argument("--weights", default="yolo11m.pt")
ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--out", default="outputs/gate")
ap.add_argument("--in_gap", type=float, default=5); ap.add_argument("--out_gap", type=float, default=150)
ap.add_argument("--video", action="store_true"); ap.add_argument("--min_frames", type=int, default=5)
ap.add_argument("--plates", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
model = YOLO(a.weights)
VEH = [k for k, v in model.names.items() if v in ("car", "truck", "bus", "motorcycle")]
summary = {}
if a.plates:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); from plates import PlateReader
for clip in a.clips:
    name = os.path.splitext(os.path.basename(clip))[0]
    cap = cv2.VideoCapture(clip); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line = a.line
    if a.line < 0:                      # auto: the camera's pan/tilt differs per clip -> find the barrier's yellow post
        ys = []                         # (largest yellow blob), use the median of its bottom over a few frames
        for fr in range(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 50):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, im = cap.read()
            if not ok: break
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (20, 120, 120), (35, 255, 255))
            n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
            if n > 1:
                k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                if st[k, cv2.CC_STAT_AREA] > 1500: ys.append(st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT])
        line = float(np.median(ys)); cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    vw = cv2.VideoWriter(f"{a.out}/{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)) if a.video else None
    state = {}; seen = collections.Counter(); trail = collections.defaultdict(list); ftrail = collections.defaultdict(list); counted = {}
    events = []; n_in = n_out = 0; i = 0
    pr = PlateReader() if a.plates else None
    while True:
        ok, frame = cap.read()
        if not ok: break
        r = model.track(frame, persist=True, classes=VEH, conf=a.conf, tracker="bytetrack.yaml", verbose=False)[0]
        if r.boxes.id is not None:
            for (x1, y1, x2, y2), tid, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist(), r.boxes.cls.int().cpu().tolist()):
                fx, fy = (x1 + x2) / 2, y2; seen[tid] += 1; trail[tid].append((int(fx), int(fy))); ftrail[tid].append((i, int(fx), int(fy), int(x2 - x1)))
                if pr is not None: pr.update(frame, tid, (x1, y1, x2, y2), i)
                d = fy - line                                           # > 0: below the post line (lot side)
                # Two counting lines: the entry arm stands at the posts, but the exit lane's arm is set back towards
                # the street, so cars waiting to leave are already ~100 px past the posts. IN = a track first seen
                # beyond the post line (d < -IN_GAP) and later inside the lot (d > MARGIN). OUT = a track first seen
                # inside the lot and later beyond the exit line (d < -OUT_GAP).
                st = state.setdefault(tid, {"street": False, "lot": False, "first": None})
                zone = "lot" if d > a.margin else "street" if d < -a.in_gap else None
                if zone and st["first"] is None: st["first"] = zone
                if tid not in counted and seen[tid] >= a.min_frames:
                    direction = None
                    if st["first"] == "street" and d > a.margin: direction = "IN"
                    elif st["first"] == "lot" and d < -a.out_gap: direction = "OUT"
                    if direction:
                        counted[tid] = direction; n_in += direction == "IN"; n_out += direction == "OUT"
                        events.append({"track": tid, "dir": direction, "frame": i, "t_s": round(i / fps, 2), "class": model.names[cls]})
                if vw is not None:
                    col = (60, 200, 60) if counted.get(tid) == "IN" else (0, 140, 255) if counted.get(tid) == "OUT" else (255, 200, 80)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                    ptxt = pr.plate(tid)[0] if pr is not None else None
                    lbl = "#%d %s %s" % (tid, counted.get(tid, ""), ptxt or "")
                    (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
                    ty = max(th + 10, int(y1) - 8)
                    cv2.rectangle(frame, (int(x1), ty - th - 8), (int(x1) + tw + 10, ty + 6), (20, 20, 20), -1)
                    cv2.putText(frame, lbl, (int(x1) + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
                    cv2.polylines(frame, [np.array(trail[tid][-60:], np.int32)], False, col, 2); cv2.circle(frame, (int(fx), int(fy)), 5, col, -1)
        if vw is not None:
            cv2.line(frame, (0, int(line)), (W, int(line)), (255, 120, 0), 2)
            cv2.rectangle(frame, (0, H - 70), (430, H), (30, 30, 30), -1)
            cv2.putText(frame, "IN %d   OUT %d   in lot %+d" % (n_in, n_out, n_in - n_out), (12, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            vw.write(frame)
        i += 1
    cap.release(); vw and vw.release()
    plates = {}
    if pr is not None:
        for tid in pr.reads:
            t, n, c = pr.plate(tid); plates[str(tid)] = {"plate": t, "reads": n, "conf": round(c, 3), "frames_seen": seen[tid]}
        for e in events: e["plate"] = plates.get(str(e["track"]), {}).get("plate")
    summary[name] = {"line_y": line, "trails": {str(t): ftrail[t][::5] for t in ftrail if seen[t] >= 15}, "IN": n_in, "OUT": n_out, "events": events, "plates": plates, "frames": i, "tracks": len(seen)}
    print(name, "line", int(line), "IN", n_in, "OUT", n_out, [(e["dir"], e["t_s"], e["class"], e.get("plate")) for e in events], flush=True)
    json.dump(summary[name], open(f"{a.out}/{name}.json", "w"), indent=1)
json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
