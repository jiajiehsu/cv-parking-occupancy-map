"""Smooth fast-forward demo (≈20 s) from frame-exact dashboard captures (report/rec/pklot, report/rec/drone).
Captures were taken by stepping the --replay dashboards one source frame at a time, so every output frame shows a
new moment (no duplicated / skipped screenshots). Writes report/dashboard_demo.mp4 (30 fps)."""
import json, os, subprocess, cv2
import numpy as np
import shutil
FF = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"   # set FFMPEG=<path> if ffmpeg is not on PATH
R = "report/rec"; W, H, FPS = 1600, 900, 30

def overlay(img, top, bottom=None, badge=None):
    v = img.copy()
    if top:
        (tw, th), _ = cv2.getTextSize(top, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(v, (W - tw - 40, H - 60), (W - 10, H - 18), (0, 0, 0), -1)
        cv2.putText(v, top, (W - tw - 25, H - 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if bottom:
        (tw, th), _ = cv2.getTextSize(bottom, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        x = (W - tw) // 2
        cv2.rectangle(v, (x - 16, H // 2 - 30), (x + tw + 16, H // 2 + 18), (0, 0, 0), -1)
        cv2.putText(v, bottom, (x, H // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA)
    if badge:
        cv2.rectangle(v, (10, H - 60), (200, H - 18), (0, 0, 0), -1)
        cv2.putText(v, badge, (22, H - 27), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2, cv2.LINE_AA)
    return v

def load(d, k): return cv2.resize(cv2.imread(f"{R}/{d}/{k:05d}.jpg"), (W, H))

out_frames = []
# PKLot: 161 time-lapse images (06:17-19:38, 5-min interval) + one pause, ~10 s
meta = json.load(open(f"{R}/pklot/meta.json")); per = 1.75; acc = 0.0
for i, m in enumerate(meta):
    img = load("pklot", i)
    if m["mode"] == "pause":
        n = int(0.8 * FPS); out_frames += [overlay(img, "||  PKLot oblique CCTV  |  paused", "Paused", None)] * n; continue
    acc += per; n = int(acc); acc -= n
    out_frames += [overlay(img, ">> x5000   PKLot oblique CCTV  |  06:17-19:38 in 10 s", None, None)] * n
# short crossfade into the drone part
a = out_frames[-1]; b = overlay(load("drone", 0), ">> x3   Drone video  |  3x speed", None, None)
for t in np.linspace(0, 1, int(0.4 * FPS)): out_frames.append(cv2.addWeighted(a, 1 - t, b, t, 0))
# Drone: every 3rd video frame (30 fps source) shown at 30 fps = 3x, ~9.4 s
nd = len([f for f in os.listdir(f"{R}/drone") if f.endswith(".jpg")])
for i in range(nd):
    out_frames.append(overlay(load("drone", i), ">> x3   Drone video  |  3x speed", None, None))
out = "report/dashboard_demo.mp4"
p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                      "-c:v", "libx264", "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for f in out_frames: p.stdin.write(f.tobytes())
p.stdin.close(); p.wait()
cv2.imwrite("report/dashboard_demo_poster.jpg", out_frames[150])
print("frames", len(out_frames), "seconds", round(len(out_frames) / FPS, 1), "MB", round(os.path.getsize(out) / 1e6, 1))
