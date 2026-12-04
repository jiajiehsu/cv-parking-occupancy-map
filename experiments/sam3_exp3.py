"""SAM 3 experiments 3 (+ tiling): on the selection day 2012-10-29 compare, all with prompt 'car', thr 0.2:
  plain | tiled (2x2 overlapping tiles + full frame, like the best YOLO) | +3 exemplar boxes | tiled +3 exemplars
Exemplars imitate a user clicking 3 parked cars once: bounding boxes of 3 occupied slots (near / middle / far rows)
in frame 80 of the selection day, reused unchanged on every frame. The best variant is then run unchanged on the two
held-out days. Appends to outputs/sam3_pucpr.json under 'exp3_tiling'."""
import sys, json, copy
import numpy as np
sys.path.insert(0, 'src')
import pipeline, detector
base = json.load(open('configs/pklot_pucpr.json'))
res = json.load(open('outputs/sam3_pucpr.json'))
L = json.load(open(base['layout'])); gt = json.load(open(base['gt']))
poly = {s['id']: np.array(s['polygon']) for s in L['slots']}
occ80 = [int(k) for k, v in gt['80'].items() if v == 1]
picks = []
for row in ((1, 22), (45, 66), (89, 100)):          # one car from a near, middle and far row
    c = [s for s in occ80 if row[0] <= s <= row[1]]
    if c:
        p = poly[c[len(c) // 2]]; picks.append([float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())])
print('exemplars', picks)
D = detector.Sam3Detector('car', 0.2)
def b(cfg):
    D.tile = cfg.get('tile', False); D.exemplars = cfg.get('exemplar_boxes')
    D.name = "sam3:'car' thr0.2%s%s" % (' tiled' if D.tile else '', ' +%d ex' % len(D.exemplars) if D.exemplars else '')
    return D
pipeline.build = b
KEYS = ('slot_accuracy', 'occupied_recall', 'free_recall', 'occupancy_rate_MAE_pct', 'count_MAE', 'fps')
variants = {'plain': {}, 'tiled': {'tile': True}, '+3 exemplars': {'exemplar_boxes': picks}, 'tiled +3 exemplars': {'tile': True, 'exemplar_boxes': picks}}
out = {'exemplars': picks, 'selection_2012-10-29': {}, 'heldout': {}}
for name, v in variants.items():
    c = copy.deepcopy(base); c['detector'] = dict(type='sam3', prompt='car', threshold=0.2, **v); c['out_dir'] = 'outputs/sam3/exp3_%s' % name.replace(' ', '_').replace('+', 'p')
    s = pipeline.run(c); out['selection_2012-10-29'][name] = {k: float(s[k]) for k in KEYS}
    res['exp3_tiling'] = out; json.dump(res, open('outputs/sam3_pucpr.json', 'w'), indent=1)
best = max(out['selection_2012-10-29'], key=lambda k: out['selection_2012-10-29'][k]['slot_accuracy']); print('BEST', best)
for day, w in (('2012-10-11', 'Rainy'), ('2012-11-08', 'Cloudy')):
    c = copy.deepcopy(base)
    c.update(video='data/pklot/PUCPR_%s/frames.txt' % day, gt='data/pklot/PUCPR_%s/gt.json' % day,
             layout='configs/pklot_PUCPR_%s_slots.json' % day, out_dir='outputs/sam3/exp3_heldout_%s' % day,
             detector=dict(type='sam3', prompt='car', threshold=0.2, **variants[best]))
    s = pipeline.run(c); out['heldout']['%s %s | %s' % (day, w, best)] = {k: float(s[k]) for k in KEYS}
    res['exp3_tiling'] = out; json.dump(res, open('outputs/sam3_pucpr.json', 'w'), indent=1)
for p in ('selection_2012-10-29', 'heldout'):
    for k, v in out[p].items(): print(p, '|', k, 'acc %.4f occR %.4f freeR %.4f MAE %.2f fps %.2f' % tuple(v[x] for x in ('slot_accuracy', 'occupied_recall', 'free_recall', 'occupancy_rate_MAE_pct', 'fps')))
