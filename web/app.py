"""Real-time web dashboard.

python web/app.py configs/<scene>.json [--port 8000] [--loop]
Open http://127.0.0.1:8000 . A worker thread plays the video at real-time pace (frames that arrive while the
detector is busy are skipped, like a live camera), updates slot occupancy, and serves:
  /                    dashboard (camera stream + live 2D map + statistics + occupancy-rate chart + player controls)
  /stream/camera       MJPEG of the annotated camera view
  /api/layout          2D-map slot polygons
  /api/state           current occupancy + playback state (polled by the page)
  /api/control  POST   {"action": "play" | "pause" | "toggle" | "seek", "frame": N}
"""
import sys, os, json, time, threading, argparse
import numpy as np
import cv2
from flask import Flask, Response, jsonify, send_from_directory, request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from layout import Layout
from detector import build
from occupancy import OccupancyEstimator
from render import draw_camera, MapRenderer
from pipeline import Stabilizer

app = Flask(__name__, static_folder=os.path.join(ROOT, "web"))
S = {"jpg": None, "jpg_id": 0, "state": {}, "history": [], "lock": threading.Lock(), "paused": False, "seek": None}


def open_source(cfg):
    src = os.path.join(ROOT, cfg["video"])
    if src.endswith(".txt"):  # time-lapse given as a list of image paths
        return [l.strip() for l in open(src, encoding="utf-8") if l.strip()], None
    if os.path.isdir(src):
        return sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith((".jpg", ".png"))), None
    return None, src


def worker(cfg, loop, replay=False):
    layout = Layout.load(os.path.join(ROOT, cfg["layout"]))
    oc = cfg.get("occupancy", {})
    if replay:   # play back a finished pipeline run (annotated camera.mp4 + timeline.json): no GPU, every frame shown
        out_dir = os.path.join(ROOT, cfg["out_dir"])
        timeline = json.load(open(os.path.join(out_dir, "timeline.json")))
        summ = json.load(open(os.path.join(out_dir, "summary.json")))
        det_name = summ.get("detector", "") + " (replay of a recorded run)"
        replay_lat = int(1000 / summ["fps"]) if summ.get("fps") else 0   # mean per-frame time measured in that run
        files, vpath = None, os.path.join(out_dir, "camera.mp4")
    else:
        det = build(cfg["detector"])
        files, vpath = open_source(cfg)
    new_est = lambda: OccupancyEstimator(layout, oc.get("footprint", 0.5), oc.get("min_cover", 0.25), oc.get("switch_frames", 1))
    est = new_est()
    S["map"] = MapRenderer(layout)
    S["layout"] = layout
    is_dir = files is not None
    period = float(cfg.get("frame_period_s", 1.0))  # time-lapse: seconds between images in the dashboard
    cap = None if is_dir else cv2.VideoCapture(vpath)
    fps = 1.0 / period if is_dir else (cap.get(cv2.CAP_PROP_FPS) or 30)
    n_total = len(files) if is_dir else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    play = 0.0        # playback clock in frames; advances with wall time while playing (live pace, frames may be skipped)
    pos = -1          # last decoded / processed frame
    last_wall = time.time(); stab = None
    while True:
        now = time.time()
        with S["lock"]:
            seek, S["seek"] = S["seek"], None
            paused = S["paused"]
        if seek is not None:
            play = float(min(max(int(seek), 0), n_total - 1))
            est = new_est(); stab = None            # restart hysteresis / stabiliser at the new position
            with S["lock"]:
                S["history"] = [h for h in S["history"] if h["t"] < play / fps]
        elif not paused:
            play += (now - last_wall) * fps
        last_wall = now
        target = int(play)
        if target >= n_total:                       # end of video
            with S["lock"]:
                if loop:
                    S["seek"] = 0; S["history"] = []
                else:
                    S["paused"] = True
            play = n_total - 1
            continue
        if target == pos and seek is None:          # paused, or nothing new yet
            with S["lock"]:
                if S["state"]:
                    S["state"] = dict(S["state"], paused=paused, wall=time.strftime("%H:%M:%S"))
            time.sleep(0.05)
            continue
        if is_dir:
            f = cv2.imread(files[target]); pos = target
        else:
            if target < pos or target > pos + 2 * fps:   # jump: seek the decoder directly
                cap.set(cv2.CAP_PROP_POS_FRAMES, target); pos = target - 1
            while pos < target - 1:
                cap.grab(); pos += 1
            ok, f = cap.read(); pos += 1
            if not ok:
                play = n_total; continue
        if cfg.get("stabilize") and not replay:
            stab = stab or Stabilizer(f)
            f = stab(f)
        t0 = time.time()
        if replay:
            row = timeline[min(pos, len(timeline) - 1)]
            state = np.array([row["slots"].get(str(s), 0) for s in layout.ids]); cam = f
            nveh, name = row.get("vehicles", 0), det_name
        else:
            boxes = det.detect(f)
            state, cover, owner = est.update(boxes)
            cam = draw_camera(f, layout, state, boxes, cfg.get("title", ""))
            nveh, name = int(len(boxes)), det.name
        ok, jpg = cv2.imencode(".jpg", cam, [cv2.IMWRITE_JPEG_QUALITY, 80])
        k = int(state.sum())
        with S["lock"]:
            paused = S["paused"]
        st = {"frame": pos, "frames_total": n_total, "fps": fps, "video_time": round(pos / fps, 1),
              "duration": round(n_total / fps, 1), "paused": paused, "occupied": k,
              "total": len(state), "free": len(state) - k, "rate": round(k / max(len(state), 1), 4),
              "vehicles": int(nveh), "latency_ms": replay_lat if replay else int(1000 * (time.time() - t0)),
              "slots": {str(s): int(v) for s, v in zip(layout.ids, state)}, "detector": name,
              "title": cfg.get("title", ""), "wall": time.strftime("%H:%M:%S")}
        with S["lock"]:
            S["jpg"] = jpg.tobytes(); S["jpg_id"] += 1; S["state"] = st
            S["history"].append({"t": st["video_time"], "rate": st["rate"]}); S["history"] = S["history"][-600:]


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/stream/camera")
def stream_camera():
    def gen():
        last, t_last = -1, 0.0
        while True:
            with S["lock"]:
                j, jid = S["jpg"], S["jpg_id"]
            # send each new frame; while paused, resend the current one every 2 s so the stream stays alive
            if j is not None and (jid != last or time.time() - t_last > 2):
                last, t_last = jid, time.time()
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
            time.sleep(0.03)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/layout")
def api_layout():
    m = S.get("map")
    if m is None:
        return jsonify({"ready": False})
    return jsonify({"ready": True, "width": m.W, "height": m.H, "slots": m.svg_polygons()})


@app.route("/api/state")
def api_state():
    with S["lock"]:
        return jsonify({"state": S["state"], "history": S["history"][-300:], "paused": S["paused"]})


@app.route("/api/control", methods=["POST"])
def api_control():
    c = request.get_json(force=True, silent=True) or {}
    a = c.get("action")
    with S["lock"]:
        if a == "pause":
            S["paused"] = True
        elif a == "play":
            S["paused"] = False
        elif a == "toggle":
            S["paused"] = not S["paused"]
        elif a == "seek" and "frame" in c:
            S["seek"] = int(c["frame"])
        else:
            return jsonify({"ok": False, "error": "unknown action"}), 400
        return jsonify({"ok": True, "paused": S["paused"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--loop", action="store_true")
    ap.add_argument("--replay", action="store_true", help="play back outputs/<scene>/camera.mp4 + timeline.json (no detector)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(ROOT, a.config) if not os.path.isabs(a.config) else a.config, encoding="utf-8"))
    threading.Thread(target=worker, args=(cfg, a.loop, a.replay), daemon=True).start()
    import logging; logging.getLogger("werkzeug").setLevel(logging.WARNING)   # no per-request log spam
    print("dashboard: http://%s:%d" % (a.host, a.port), flush=True)
    app.run(host=a.host, port=a.port, threaded=True)
