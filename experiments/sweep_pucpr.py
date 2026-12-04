"""Detector / threshold sweep on PKLot PUCPR with ground truth. Writes outputs/sweep_pucpr.json."""
import sys, json, copy
sys.path.insert(0, 'src')
from pipeline import run
base = json.load(open('configs/pklot_pucpr.json'))
dets = {
    'yolo11m_1280': {"type": "yolo", "weights": "yolo11m.pt", "classes": ["car", "truck"], "conf": 0.25, "imgsz": 1280},
    'yolo11m_1920_c01': {"type": "yolo", "weights": "yolo11m.pt", "classes": ["car", "truck"], "conf": 0.1, "imgsz": 1920},
    'yolo11x_1920_c01_tile': {"type": "yolo", "weights": "yolo11x.pt", "classes": ["car", "truck"], "conf": 0.1, "imgsz": 1920, "tile": True},
    'obb_m_1280': {"type": "yolo-obb", "weights": "yolo11m-obb.pt", "conf": 0.25, "imgsz": 1280},
}
res = {}
for dn, dc in dets.items():
    for fp, mc in ((0.5, 0.25), (1.0, 0.3)):
        c = copy.deepcopy(base); c['detector'] = dc; c['occupancy'] = {"footprint": fp, "min_cover": mc, "switch_frames": 1}
        c['out_dir'] = 'outputs/sweep/%s_fp%s_mc%s' % (dn, fp, mc)
        s = run(c)
        res['%s fp%s mc%s' % (dn, fp, mc)] = {k: s[k] for k in ('slot_accuracy', 'occupied_recall', 'free_recall', 'occupancy_rate_MAE_pct', 'fps')}
json.dump(res, open('outputs/sweep_pucpr.json', 'w'), indent=1)
for k, v in res.items(): print('%-38s' % k, v)
