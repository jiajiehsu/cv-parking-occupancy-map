"""Prepare one PKLot camera-day as a time-lapse 'video' with slot polygons and per-frame ground truth.

python tools/prepare_pklot.py --lot UFPR05 --weather Sunny --day 2013-03-12
  -> data/pklot/<lot>_<day>/frames.txt          (image paths in time order; usable as pipeline "video")
     data/pklot/<lot>_<day>/timelapse.mp4       (same frames as a video, 4 fps)
     configs/pklot_<lot>_<day>_slots.json       (slot polygons from the XML; homography added separately)
     data/pklot/<lot>_<day>/gt.json             ({frame_index: {slot_id: 0/1}})
"""
import os, sys, glob, json, argparse, tarfile, subprocess
import xml.etree.ElementTree as ET
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--tar", default="data/raw/PKLot.tar.gz")
ap.add_argument("--lot", default="UFPR05"); ap.add_argument("--weather", default="Sunny"); ap.add_argument("--day", default=None)
a = ap.parse_args()
root = "data/raw/PKLot_extract"
pattern = "PKLot/PKLot/%s/%s/" % (a.lot, a.weather)
if not glob.glob(os.path.join(root, pattern, "*")):
    os.makedirs(root, exist_ok=True)
    print("extracting", pattern, "(streams through the whole archive, a few minutes)")
    subprocess.run(["tar", "-xzf", a.tar, "-C", root, "--wildcards", pattern + "*"], check=True)
days = sorted(os.listdir(os.path.join(root, pattern)))
print("days:", days)
day = a.day or max(days, key=lambda d: len(glob.glob(os.path.join(root, pattern, d, "*.jpg"))))
imgs = sorted(glob.glob(os.path.join(root, pattern, day, "*.jpg")))
print("day", day, "images", len(imgs))
out = "data/pklot/%s_%s" % (a.lot, day); os.makedirs(out, exist_ok=True)


def parse(xml):
    r = ET.parse(xml).getroot(); sp = {}
    for s in r.findall("space"):
        pts = [[float(p.get("x")), float(p.get("y"))] for p in s.find("contour").findall("point")]
        occ = s.get("occupied")
        sp[int(s.get("id"))] = (pts, None if occ is None else int(occ))
    return sp


first = None; gt = {}; frames = []
for img in imgs:
    xml = img[:-4] + ".xml"
    if not os.path.exists(xml):
        continue
    sp = parse(xml)
    if first is None:
        first = sp
    i = len(frames); frames.append(os.path.abspath(img))
    gt[str(i)] = {str(k): v[1] for k, v in sp.items() if v[1] is not None}
im0 = cv2.imread(frames[0]); H, W = im0.shape[:2]
layout = {"image_size": [W, H], "source": "PKLot %s %s %s" % (a.lot, a.weather, day),
          "slots": [{"id": k, "polygon": v[0]} for k, v in sorted(first.items()) if len(v[0]) >= 3]}
json.dump(layout, open("configs/pklot_%s_%s_slots.json" % (a.lot, day), "w"), indent=1)
json.dump(gt, open(os.path.join(out, "gt.json"), "w"))
open(os.path.join(out, "frames.txt"), "w").write("\n".join(frames))
vw = cv2.VideoWriter(os.path.join(out, "timelapse.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4, (W, H))
for f in frames:
    vw.write(cv2.imread(f))
vw.release()
cv2.imwrite(os.path.join(out, "first.jpg"), im0)
occ = [sum(v.values()) / max(len(v), 1) for v in gt.values()]
print("frames", len(frames), "slots", len(layout["slots"]), "occupancy range %.2f-%.2f" % (min(occ), max(occ)),
      "first/last", os.path.basename(frames[0]), os.path.basename(frames[-1]))
