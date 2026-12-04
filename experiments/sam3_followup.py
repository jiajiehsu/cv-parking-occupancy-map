"""SAM 3 follow-up: lower thresholds (0.2, 0.1) for prompt 'car' on the selection day, then the better one unchanged on
the two held-out days. Also a miss diagnosis on the selection day: for occupied slots predicted free, was there no
SAM 3 box at all, or a box that covered the slot too little? Appends to outputs/sam3_pucpr.json."""
import sys, json, copy
import numpy as np
sys.path.insert(0, 'src')
import pipeline, detector
from layout import Layout
from occupancy import OccupancyEstimator
base = json.load(open('configs/pklot_pucpr.json'))
res = json.load(open('outputs/sam3_pucpr.json'))
D = detector.Sam3Detector('car', 0.2)
pipeline.build = lambda cfg: (setattr(D, 'thr', cfg['threshold']) or setattr(D, 'name', "sam3:'car' thr%.2f" % cfg['threshold']) or D)
KEYS = ('slot_accuracy', 'occupied_recall', 'free_recall', 'occupancy_rate_MAE_pct', 'count_MAE', 'fps')
for thr in (0.2, 0.1):
    c = copy.deepcopy(base); c['detector'] = {'type': 'sam3', 'prompt': 'car', 'threshold': thr}; c['out_dir'] = 'outputs/sam3/sel_car_%s' % thr
    s = pipeline.run(c); res['selection_2012-10-29']['car | thr %s' % thr] = {k: float(s[k]) for k in KEYS}
best = max(res['selection_2012-10-29'], key=lambda k: res['selection_2012-10-29'][k]['slot_accuracy'])
thr = float(best.split(' | thr ')[1]); print('BEST on selection day:', best)
if thr < 0.3:
    for day, w in (('2012-10-11', 'Rainy'), ('2012-11-08', 'Cloudy')):
        c = copy.deepcopy(base)
        c.update(video='data/pklot/PUCPR_%s/frames.txt' % day, gt='data/pklot/PUCPR_%s/gt.json' % day,
                 layout='configs/pklot_PUCPR_%s_slots.json' % day, out_dir='outputs/sam3/heldout_%s_thr%s' % (day, thr),
                 detector={'type': 'sam3', 'prompt': 'car', 'threshold': thr})
        s = pipeline.run(c); res['heldout']['%s %s | car thr %s' % (day, w, thr)] = {k: float(s[k]) for k in KEYS}
# miss diagnosis at the best threshold, selection day
D.thr = thr
L = Layout.load(base['layout']); est = OccupancyEstimator(L, 1.0, 0.3)
gt = json.load(open(base['gt'])); frames = open(base['video']).read().split('\n')
import cv2
nobox = lowcover = total = 0
for i in range(0, len(frames), 4):
    b = D.detect(cv2.imread(frames[i])); occ, cover, owner = est.raw(b)
    for j, sid in enumerate(L.ids):
        if gt[str(i)].get(str(sid)) == 1 and not occ[j]:
            total += 1
            if cover[j] > 0: lowcover += 1
            else: nobox += 1
res['miss_diagnosis'] = {'threshold': thr, 'missed_occupied_slots_sampled': total, 'no_box_overlapping': nobox, 'box_but_cover_below_0.3': lowcover}
json.dump(res, open('outputs/sam3_pucpr.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
