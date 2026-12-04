"""Inspect candidate videos: resolution, fps, duration, camera motion (median ORB feature displacement between the first
frame and frames at 25/50/75/100% of the clip), and save a contact sheet of first/middle/last frames."""
import sys, glob, os, cv2, numpy as np
out = sys.argv[1] if len(sys.argv) > 1 else "outputs/inspect"
os.makedirs(out, exist_ok=True)
orb = cv2.ORB_create(2000); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
def grab(cap, i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read(); return f if ok else None
for v in sorted(glob.glob("data/videos/*.mp4")):
    cap = cv2.VideoCapture(v); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    f0 = grab(cap, 0); g0 = cv2.cvtColor(cv2.resize(f0, (960, int(960 * H / W))), cv2.COLOR_BGR2GRAY)
    k0, d0 = orb.detectAndCompute(g0, None); shifts = []; frames = [f0]
    for q in (0.25, 0.5, 0.75, 0.999):
        f = grab(cap, int((n - 1) * q))
        if f is None: shifts.append(np.nan); continue
        frames.append(f)
        g = cv2.cvtColor(cv2.resize(f, (960, int(960 * H / W))), cv2.COLOR_BGR2GRAY); k, d = orb.detectAndCompute(g, None)
        m = bf.match(d0, d)
        shifts.append(float(np.median([np.hypot(*(np.subtract(k[x.trainIdx].pt, k0[x.queryIdx].pt))) for x in m])) if m else np.nan)
    print("%-16s %dx%d %.1ffps %5.1fs  median feature shift (px @960w) at 25/50/75/100%%: %s" % (os.path.basename(v), W, H, fps, n / max(fps, 1), [round(s, 1) for s in shifts]))
    sheet = np.concatenate([cv2.resize(frames[i], (640, int(640 * H / W))) for i in (0, 2, len(frames) - 1)], 1)
    cv2.imwrite(os.path.join(out, os.path.basename(v)[:-4] + "_sheet.jpg"), sheet)
