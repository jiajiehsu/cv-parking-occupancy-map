"""Held-out check: run the configuration chosen on 2012-10-29 (Sunny) unchanged on two other PUCPR days
(2012-10-11 Rainy, 2012-11-08 Cloudy), plus the fast real-time setting. Same camera, so the homography is copied."""
import sys, json, copy
sys.path.insert(0, 'src')
from pipeline import run
base = json.load(open('configs/pklot_pucpr.json'))
H = json.load(open(base['layout']))['homography']
fast = {"type": "yolo", "weights": "yolo11m.pt", "classes": ["car", "truck"], "conf": 0.1, "imgsz": 1920}
res = {}
for day, w in (('2012-10-11', 'Rainy'), ('2012-11-08', 'Cloudy')):
    lp = 'configs/pklot_PUCPR_%s_slots.json' % day
    L = json.load(open(lp)); L['homography'] = H; json.dump(L, open(lp, 'w'), indent=1)
    for name, det in (('best (yolo11x tiled)', base['detector']), ('fast (yolo11m 1920)', fast)):
        c = copy.deepcopy(base); c.update(video='data/pklot/PUCPR_%s/frames.txt' % day, gt='data/pklot/PUCPR_%s/gt.json' % day,
                                         layout=lp, detector=det, out_dir='outputs/heldout/%s_%s' % (day, name.split()[0]))
        s = run(c)
        res['%s %s | %s' % (day, w, name)] = {k: s[k] for k in ('slot_accuracy', 'occupied_recall', 'free_recall', 'occupancy_rate_MAE_pct', 'count_MAE', 'fps')}
json.dump(res, open('outputs/heldout_pucpr.json', 'w'), indent=1)
for k, v in res.items(): print('%-42s' % k, {a: float(b) for a, b in v.items()})
