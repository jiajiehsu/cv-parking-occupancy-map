"""SAM 3 vs YOLO on PKLot PUCPR (proposal experiments 1-2).
Step A (selection day 2012-10-29): prompts x thresholds.  Step B (held-out 2012-10-11 Rainy, 2012-11-08 Cloudy):
the best prompt/threshold of step A, unchanged. YOLO numbers for the same days are in outputs/heldout_pucpr.json /
outputs/sweep_pucpr.json. Writes outputs/sam3_pucpr.json."""
import sys, json, copy, gc
sys.path.insert(0, 'src')
import pipeline, detector
base = json.load(open('configs/pklot_pucpr.json'))
_cache = {}
def cached_build(cfg):  # load SAM 3 once, only change prompt/threshold
    if cfg.get('type') != 'sam3':
        return detector.build(cfg)
    if 'm' not in _cache:
        _cache['m'] = detector.Sam3Detector(cfg['prompt'], cfg['threshold'])
    d = _cache['m']; d.prompt, d.thr = cfg['prompt'], cfg['threshold']
    d.name = "sam3:'%s' thr%.2f" % (d.prompt, d.thr)
    return d
pipeline.build = cached_build
KEYS = ('slot_accuracy', 'occupied_recall', 'free_recall', 'occupancy_rate_MAE_pct', 'count_MAE', 'fps')
res = {'selection_2012-10-29': {}, 'heldout': {}}
for prompt in ('car', 'parked car', 'vehicle'):
    for thr in (0.3, 0.5):
        c = copy.deepcopy(base); c['detector'] = {'type': 'sam3', 'prompt': prompt, 'threshold': thr}
        c['out_dir'] = 'outputs/sam3/sel_%s_%s' % (prompt.replace(' ', '_'), thr)
        s = pipeline.run(c)
        res['selection_2012-10-29']['%s | thr %s' % (prompt, thr)] = {k: float(s[k]) for k in KEYS}
        json.dump(res, open('outputs/sam3_pucpr.json', 'w'), indent=1)
best = max(res['selection_2012-10-29'], key=lambda k: res['selection_2012-10-29'][k]['slot_accuracy'])
prompt, thr = best.split(' | thr ')[0], float(best.split(' | thr ')[1])
print('BEST on selection day:', best)
for day, w in (('2012-10-11', 'Rainy'), ('2012-11-08', 'Cloudy')):
    c = copy.deepcopy(base)
    c.update(video='data/pklot/PUCPR_%s/frames.txt' % day, gt='data/pklot/PUCPR_%s/gt.json' % day,
             layout='configs/pklot_PUCPR_%s_slots.json' % day, out_dir='outputs/sam3/heldout_%s' % day,
             detector={'type': 'sam3', 'prompt': prompt, 'threshold': thr})
    s = pipeline.run(c)
    res['heldout']['%s %s | %s thr %s' % (day, w, prompt, thr)] = {k: float(s[k]) for k in KEYS}
    json.dump(res, open('outputs/sam3_pucpr.json', 'w'), indent=1)
for part in res:
    for k, v in res[part].items(): print(part, '|', k, v)
