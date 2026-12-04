"""Experiment 3 redo with TIGHT exemplar boxes. The first run used slot-polygon bounding boxes (they include pavement),
which made SAM 3 mark empty slots occupied. Here the 3 exemplars are the tiled-SAM 3 'car' boxes that best cover the
same 3 occupied slots in frame 80 (near / middle / far row) - i.e. boxes drawn around the cars themselves.
Selection day only first; if a variant beats 'tiled' (0.9976) it is run on the held-out days."""
import sys, json, copy, cv2
import numpy as np
sys.path.insert(0, 'src')
import pipeline, detector
base = json.load(open('configs/pklot_pucpr.json'))
res = json.load(open('outputs/sam3_pucpr.json'))
slot_boxes = res['exp3_tiling']['exemplars']
D = detector.Sam3Detector('car', 0.2, tile=True)
f80 = cv2.imread(open(base['video']).read().split('\n')[80])
dets = D.detect(f80)
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy + 1e-9)
tight = []
for sb in slot_boxes:
    j = int(np.argmax([iou(sb, d[:4]) for d in dets])); tight.append([round(float(v), 1) for v in dets[j][:4]])
print('slot boxes ', slot_boxes); print('tight boxes', tight)
g = f80.copy()
for b in slot_boxes: cv2.rectangle(g, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 255), 1)
for b in tight: cv2.rectangle(g, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
cv2.imwrite('outputs/inspect/exemplars_slot_vs_tight.jpg', g)
def b(cfg):
    D.tile = cfg.get('tile', False); D.exemplars = cfg.get('exemplar_boxes')
    D.name = "sam3:'car' thr0.2%s%s" % (' tiled' if D.tile else '', ' +3 tight ex' if D.exemplars else '')
    return D
pipeline.build = b
KEYS = ('slot_accuracy', 'occupied_recall', 'free_recall', 'occupancy_rate_MAE_pct', 'count_MAE', 'fps')
out = {'tight_exemplars': tight, 'selection_2012-10-29': {}, 'heldout': {}}
for name, v in (('+3 tight exemplars', {'exemplar_boxes': tight}), ('tiled +3 tight exemplars', {'tile': True, 'exemplar_boxes': tight})):
    c = copy.deepcopy(base); c['detector'] = dict(type='sam3', prompt='car', threshold=0.2, **v); c['out_dir'] = 'outputs/sam3/exp3b_%s' % name.replace(' ', '_').replace('+', 'p')
    s = pipeline.run(c); out['selection_2012-10-29'][name] = {k: float(s[k]) for k in KEYS}
    res['exp3b_tight'] = out; json.dump(res, open('outputs/sam3_pucpr.json', 'w'), indent=1)
for k, v in out['selection_2012-10-29'].items():
    print('selection |', k, 'acc %.4f occR %.4f freeR %.4f MAE %.2f fps %.2f' % tuple(v[x] for x in ('slot_accuracy', 'occupied_recall', 'free_recall', 'occupancy_rate_MAE_pct', 'fps')))
