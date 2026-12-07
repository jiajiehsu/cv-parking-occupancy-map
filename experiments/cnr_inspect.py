"""Contact sheet: one frame of each CNR-EXT camera (same 30-min slot of one day) with its slot boxes and ids."""
import csv, glob, os, cv2
import numpy as np
R = "data/cnrpark"; day = "2015-11-12"
tiles = []
for c in range(1, 10):
    boxes = list(csv.DictReader(open(f"{R}/camera{c}.csv")))
    imgs = sorted(glob.glob(f"{R}/FULL_IMAGE_1000x750/SUNNY/{day}/camera{c}/*.jpg"))
    im = cv2.imread(imgs[len(imgs) // 2]); s = 1000 / 2592
    for b in boxes:
        x, y, w, h = (int(float(b[k]) * s) for k in ("X", "Y", "W", "H"))
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 255), 1)
        cv2.putText(im, b["SlotId"], (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    cv2.putText(im, "camera%d  %s" % (c, os.path.basename(imgs[len(imgs) // 2])), (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    tiles.append(im)
    cv2.imwrite(f"outputs/inspect/cnr_cam{c}.jpg", im)
rows = [np.concatenate(tiles[i:i + 3], 1) for i in (0, 3, 6)]
cv2.imwrite("outputs/inspect/cnr_all.jpg", cv2.resize(np.concatenate(rows, 0), None, fx=0.6, fy=0.6))
print(open(f"{R}/camera1.csv").read()[:300])
