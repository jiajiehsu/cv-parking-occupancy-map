"""Run one detector over every CNR-EXT full image once and cache the boxes (resumable).
usage: python experiments/cnr_detect.py [--det yolo11x_tile]   -> outputs/cnr/dets_<name>.jsonl
Each line: {"key": "<camera>|<datetime>", "camera": c, "datetime": ..., "weather": W, "boxes": [[x1,y1,x2,y2,score],...]}"""
import sys, os, csv, json, time, argparse
sys.path.insert(0, "src")
import cv2
from detector import build

DETS = {
    "yolo11x_tile": {"type": "yolo", "weights": "yolo11x.pt", "classes": ["car", "truck", "bus"], "conf": 0.1, "imgsz": 1920, "tile": True},
    "yolo11m_1280": {"type": "yolo", "weights": "yolo11m.pt", "classes": ["car", "truck", "bus"], "conf": 0.1, "imgsz": 1280},
}
WEATHER = {"S": "SUNNY", "O": "OVERCAST", "R": "RAINY"}
ap = argparse.ArgumentParser(); ap.add_argument("--det", default="yolo11x_tile"); ap.add_argument("--device", default=None)
a = ap.parse_args()
os.makedirs("outputs/cnr", exist_ok=True)
out = f"outputs/cnr/dets_{a.det}.jsonl"
done = set()
if os.path.exists(out):
    done = {json.loads(l)["key"] for l in open(out, encoding="utf-8") if l.strip()}
frames = sorted({(r["camera"], r["datetime"], r["weather"]) for r in csv.DictReader(open("data/cnrpark/CNRPark+EXT.csv"))
                 if r["image_url"].startswith("CNR-EXT")})
todo = [f for f in frames if "%s|%s" % (f[0], f[1]) not in done]
print("frames", len(frames), "done", len(done), "todo", len(todo), flush=True)
det = build(dict(DETS[a.det], **({"device": a.device} if a.device else {}))); t0 = time.time()
with open(out, "a", encoding="utf-8") as fo:
    for n, (cam, dt, w) in enumerate(todo):
        day, hm = dt.split("_"); hm = hm.replace(".", "")
        path = f"data/cnrpark/FULL_IMAGE_1000x750/{WEATHER[w]}/{day}/camera{int(cam)}/{day}_{hm}.jpg"
        img = cv2.imread(path)
        if img is None:
            print("missing", path, flush=True); continue
        b = None
        for attempt in range(240):                       # GPU shared with other apps: wait for VRAM instead of dying
            try:
                b = det.detect(img); break
            except Exception as e:
                if "out of memory" not in str(e).lower(): raise
                import torch; torch.cuda.empty_cache()
                if attempt % 10 == 0: print("CUDA OOM (other programs hold the GPU), waiting... attempt %d" % attempt, flush=True)
                time.sleep(30)
        if b is None:
            print("gave up after waiting 2 h for GPU memory", flush=True); break
        fo.write(json.dumps({"key": "%s|%s" % (cam, dt), "camera": int(cam), "datetime": dt, "weather": w,
                             "boxes": [[round(float(v), 1) for v in r[:4]] + [round(float(r[4]), 3)] for r in b]}) + "\n")
        if n % 100 == 0:
            fo.flush(); el = time.time() - t0
            print("%d/%d  %.2f img/s  eta %.0f min" % (n, len(todo), (n + 1) / el, (len(todo) - n) / ((n + 1) / el) / 60), flush=True)
print("done", round(time.time() - t0), "s", flush=True)
