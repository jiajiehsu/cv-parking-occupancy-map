"""Assemble report/dashboard_demo.mp4 from browser captures in report/rec/{a,b} (timestamps kept, so playback = real time),
with short title cards and on-screen captions."""
import json, os, subprocess, cv2
import numpy as np
import shutil
FF = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"   # set FFMPEG=<path> if ffmpeg is not on PATH
R = "report/rec"; W, H, FPS = 1600, 900, 25

def card(lines, sec):
    img = np.full((H, W, 3), (32, 23, 15), np.uint8)
    for i, (t, s, c) in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
        cv2.putText(img, t, ((W - tw) // 2, 380 + i * 70), cv2.FONT_HERSHEY_SIMPLEX, s, c, 2, cv2.LINE_AA)
    return [img] * int(sec * FPS)

def caption(img, text):
    if not text: return img
    v = img.copy(); (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    x, y = (W - tw) // 2, H - 40
    cv2.rectangle(v, (x - 16, y - th - 14), (x + tw + 16, y + 14), (0, 0, 0), -1)
    cv2.putText(v, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return v

def clip(d, captions, speed=1.0):
    st = json.load(open(f"{R}/{d}/stamps.json")); frames = []
    for k, t in enumerate(st):
        nxt = st[k + 1] if k + 1 < len(st) else t + 0.2
        img = cv2.resize(cv2.imread(f"{R}/{d}/{k:05d}.jpg"), (W, H))
        cap = next((c for a, b, c in captions if a <= t < b), "")
        img = caption(img, cap)
        if speed > 1:
            cv2.putText(img, ">> x%g" % speed, (W - 170, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3, cv2.LINE_AA)
        frames += [img] * max(1, round((nxt - t) * FPS / speed))
    return frames

frames = card([("Video -> 2D parking map: live dashboard", 1.5, (255, 255, 255)),
               ("Group 1 CV Term Project", 1.0, (180, 200, 220))], 1.5)
frames += card([("1) PKLot PUCPR oblique CCTV (5-min time-lapse, 100 slots)", 1.1, (255, 255, 255)),
                ("detector: YOLO11x + 2x2 tiles   |   1 s = 5 min", 0.9, (180, 200, 220))], 1.2)
frames += clip("a", [(0, 14, "Camera view + live 2D map + statistics + occupancy curve"),
                     (14, 19, "Pause: the frame, map and counters freeze"),
                     (19, 24, "Resume"), (24, 40, "Seek with the progress bar: jump to afternoon")], speed=3.6)
frames += card([("2) Top-down drone video (293 slots, auto-extracted)", 1.1, (255, 255, 255)),
                ("detector: YOLO11m-OBB (aerial)", 0.9, (180, 200, 220))], 1.2)
frames += clip("b", [(0, 30, "Drone video: stabilised, 293 slots updated every processed frame")], speed=5)
out = "report/dashboard_demo.mp4"
p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                      "-c:v", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for f in frames: p.stdin.write(f.tobytes())
p.stdin.close(); p.wait()
print("frames", len(frames), "seconds", round(len(frames) / FPS, 1), "size MB", round(os.path.getsize(out) / 1e6, 1))
cv2.imwrite("report/dashboard_demo_poster.jpg", frames[int(2.7 * FPS) + 60])
