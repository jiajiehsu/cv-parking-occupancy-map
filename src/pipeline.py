"""Video -> per-slot occupancy -> camera overlay video, 2D-map animation, side-by-side video, timeline.

usage: python src/pipeline.py configs/<scene>.json [--max-frames N]
Config keys: video, layout, detector{...}, occupancy{footprint, min_cover, switch_frames}, stride, stabilize,
             out_dir, title, gt (optional: per-frame ground truth JSON for evaluation)
"""
import sys, os, json, time, argparse
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(__file__))
from layout import Layout
from detector import build
from occupancy import OccupancyEstimator
from render import draw_camera, MapRenderer, side_by_side


class Stabilizer:
    """Aligns every frame to the first one (ORB + partial affine) to cancel slow drift of a hovering drone."""
    def __init__(self, ref):
        self.orb = cv2.ORB_create(3000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.k0, self.d0 = self.orb.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)

    def __call__(self, f):
        k, d = self.orb.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None)
        if d is None:
            return f
        m = sorted(self.bf.match(d, self.d0), key=lambda x: x.distance)[:500]
        if len(m) < 20:
            return f
        src = np.float32([k[x.queryIdx].pt for x in m]); dst = np.float32([self.k0[x.trainIdx].pt for x in m])
        A, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if A is None:
            return f
        return cv2.warpAffine(f, A, (f.shape[1], f.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def frames(cfg, max_frames=None):
    """Yields (index, timestamp_s, frame). Supports a video file or a directory/list of images (time-lapse)."""
    src = cfg["video"]
    if os.path.isdir(src) or src.endswith(".txt"):
        files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith((".jpg", ".png"))) \
            if os.path.isdir(src) else [l.strip() for l in open(src) if l.strip()]
        for i, f in enumerate(files[:max_frames] if max_frames else files):
            yield i, float(i), cv2.imread(f)
        return
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    stride = int(cfg.get("stride", 1)); i = 0; n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            yield i, i / fps, f
            n += 1
            if max_frames and n >= max_frames:
                break
        i += 1


def run(cfg, max_frames=None):
    out = cfg.get("out_dir", "outputs/run"); os.makedirs(out, exist_ok=True)
    layout = Layout.load(cfg["layout"])
    det = build(cfg["detector"])
    occ_cfg = cfg.get("occupancy", {})
    est = OccupancyEstimator(layout, occ_cfg.get("footprint", 0.5), occ_cfg.get("min_cover", 0.25), occ_cfg.get("switch_frames", 1))
    mapr = MapRenderer(layout)
    title = cfg.get("title", "")
    gt = json.load(open(cfg["gt"])) if cfg.get("gt") else None
    out_fps = float(cfg.get("out_fps", 10))
    writers = {}
    timeline, conf_counts = [], np.zeros((2, 2), int)
    stab = None; t0 = time.time(); n = 0
    for i, ts, f in frames(cfg, max_frames):
        if cfg.get("stabilize"):
            stab = stab or Stabilizer(f)
            f = stab(f)
        boxes = det.detect(f)
        state, cover, owner = est.update(boxes)
        cam = draw_camera(f, layout, state, boxes if cfg.get("draw_boxes", True) else None, title)
        mp = mapr.render(state, "2D map  t=%.1fs" % ts if not gt else "2D map  frame %d" % i)
        sbs = side_by_side(cam, mp)
        for name, img in (("camera", cam), ("map", mp), ("side_by_side", sbs)):
            if name not in writers:
                writers[name] = cv2.VideoWriter(os.path.join(out, name + ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), out_fps,
                                                (img.shape[1], img.shape[0]))
            writers[name].write(img)
        rec = {"frame": i, "t": round(ts, 2), "occupied": int(state.sum()), "total": len(state),
               "rate": round(float(state.mean()), 4), "vehicles": int(len(boxes)),
               "slots": {str(s): int(v) for s, v in zip(layout.ids, state)}}
        if gt is not None and str(i) in gt:
            g = gt[str(i)]
            y = np.array([g.get(str(s), -1) for s in layout.ids]); m = y >= 0
            for a, b in zip(y[m], state[m].astype(int)):
                conf_counts[a, b] += 1
            rec["gt_occupied"] = int((y == 1).sum()); rec["gt_rate"] = round(float((y[m] == 1).mean()), 4)
            rec["slot_acc"] = round(float((y[m] == state[m]).mean()), 4)
        timeline.append(rec); n += 1
        if n == 1:
            cv2.imwrite(os.path.join(out, "first_camera.png"), cam); cv2.imwrite(os.path.join(out, "first_map.png"), mp)
    for w in writers.values():
        w.release()
    dt = time.time() - t0
    summary = {"frames": n, "seconds": round(dt, 1), "fps": round(n / max(dt, 1e-9), 2), "detector": det.name,
               "slots": len(layout.slots)}
    if conf_counts.sum():
        tn, fp, fn, tp = conf_counts[0, 0], conf_counts[0, 1], conf_counts[1, 0], conf_counts[1, 1]
        rates = [(r["rate"], r["gt_rate"]) for r in timeline if "gt_rate" in r]
        summary.update({"slot_accuracy": round((tp + tn) / conf_counts.sum(), 4),
                        "occupied_precision": round(tp / max(tp + fp, 1), 4), "occupied_recall": round(tp / max(tp + fn, 1), 4),
                        "free_precision": round(tn / max(tn + fn, 1), 4), "free_recall": round(tn / max(tn + fp, 1), 4),
                        "occupancy_rate_MAE_pct": round(100 * float(np.mean([abs(a - b) for a, b in rates])), 2),
                        "count_MAE": round(float(np.mean([abs(r["occupied"] - r["gt_occupied"]) for r in timeline if "gt_occupied" in r])), 2),
                        "confusion[gt][pred]": conf_counts.tolist()})
    json.dump(timeline, open(os.path.join(out, "timeline.json"), "w"))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--max-frames", type=int)
    a = ap.parse_args()
    run(json.load(open(a.config, encoding="utf-8")), a.max_frames)
