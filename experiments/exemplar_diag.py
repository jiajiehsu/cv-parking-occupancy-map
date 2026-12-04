"""Why do exemplar boxes create false 'occupied' slots? Compare detections with/without the 3 tight exemplars on
frames where the lot is nearly empty and where the exemplar cars are absent."""
import sys, json, cv2
import numpy as np
sys.path.insert(0, 'src')
import detector
from layout import Layout
from occupancy import OccupancyEstimator
base = json.load(open('configs/pklot_pucpr.json'))
res = json.load(open('outputs/sam3_pucpr.json')); ex = res['exp3b_tight']['tight_exemplars']
gt = json.load(open(base['gt'])); frames = open(base['video']).read().split('\n')
L = Layout.load(base['layout']); est = OccupancyEstimator(L, 1.0, 0.3)
D = detector.Sam3Detector('car', 0.2)
for i in (0, 5, 150):
    f = cv2.imread(frames[i]); g = gt[str(i)]
    for name, e in (('plain', None), ('exemplars', ex)):
        D.exemplars = e; b = D.detect(f); occ, cover, owner = est.raw(b)
        fp = [sid for j, sid in enumerate(L.ids) if occ[j] and g.get(str(sid)) == 0]
        print('frame %3d gt_occ %3d | %-9s boxes %3d  false-occupied %3d  scores min/med %.2f/%.2f' % (
            i, sum(g.values()), name, len(b), len(fp), b[:, 4].min() if len(b) else 0, np.median(b[:, 4]) if len(b) else 0))
    if i == 0:
        D.exemplars = ex; b = D.detect(f); v = f.copy()
        for x1, y1, x2, y2, s in b: cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
        for x1, y1, x2, y2 in ex: cv2.rectangle(v, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.imwrite('outputs/inspect/exemplar_fp_frame0.jpg', v)
