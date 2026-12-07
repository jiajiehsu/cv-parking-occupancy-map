# cv-parking-occupancy-map

**Video → per-slot occupancy → live 2D parking map.**
Detect vehicles in a parking-lot camera, decide *occupied / free* for every painted slot, project the slots onto a
rectified top-down map, and show it all in a live web dashboard. Evaluated on PKLot with per-slot ground truth;
YOLO11 and zero-shot, text-prompted **SAM 3** are compared.

![dashboard demo](docs/demo.gif)

*Web dashboard, 20 s fast-forward ([MP4](report/dashboard_demo.mp4)): PKLot oblique camera over a whole day
(06:17–19:38), then a top-down drone video.*

## Highlights
- End-to-end: slot layout (manual or automatic) → homography to a 2D map → detection → occupancy with hysteresis →
  annotated video, map animation, live dashboard (play / pause / seek, auto-reconnect, replay mode).
- **≥ 99.3 % slot accuracy on unseen days** with settings frozen on a different day (PKLot PUCPR, rain and cloud).
- **Resolution, not the model, was the bottleneck**: 2×2 tiled inference lifts YOLO 96.6 → 99.8 % and SAM 3
  89.1 → 99.8 %.
- Zero-shot SAM 3 (prompt `"car"`) matches a COCO-trained YOLO11x on cars, at about 1/3 of the speed.

## Results (PKLot PUCPR, 100 slots)
Settings were chosen on **2012-10-29 (sunny)** only and run **unchanged** on the two held-out days.

| Detector | 10-29 (selection) | 10-11 rainy | 11-08 cloudy | Speed* |
|---|---|---|---|---|
| YOLO11m COCO, default (1280 px, conf 0.25) | 50.1 % | – | – | 12.5 fps |
| YOLO11m COCO, 1920 px, conf 0.1 (real-time) | 96.6 % | 97.6 % | 97.0 % | 8 fps |
| **YOLO11x COCO, 1920 px, conf 0.1, 2×2 tiles** | **99.76 %** | **99.36 %** | **99.95 %** | 1.2 fps |
| YOLO11m-OBB (DOTA aerial) | 72.7 % | – | – | 11 fps |
| SAM 3 `"car"`, threshold 0.2 | 89.1 % | 89.9 % | 88.6 % | 1.7 fps |
| **SAM 3 `"car"`, threshold 0.2, 2×2 tiles** | **99.76 %** | **99.26 %** | **99.70 %** | 0.45 fps |

\*RTX 4060 Ti 8 GB. Occupancy-rate MAE on the held-out days: YOLO11x tiled 0.65 % / 0.08 %, SAM 3 tiled 0.69 % / 0.31 %.

<p>
<img src="report/fig_accuracy_speed.png" width="49%">
<img src="report/fig_heldout_curves.png" width="49%">
</p>

Further findings (details in [RESULTS.md](RESULTS.md) and the [slide deck](report/CV_parking_map_results.pptx)):
- **SAM 3 prompts**: the simplest noun wins — `"car"` 88.6 % > `"vehicle"` 87.7 % ≫ `"parked car"` 69.6 %.
- **Visual exemplars do not transfer across a video**: exemplar boxes drawn on a noon frame describe *empty* slots
  once those cars leave; at 06:17 SAM 3 then marks 81 empty slots occupied.
- **Viewpoint decides the model**: COCO YOLO finds no cars in the top-down drone view, the aerial OBB model finds 285.
- **Label noise**: 71 % of YOLO's rainy-day errors come from three frames whose ground truth drops 69 → 36 cars while
  the images do not change.

<p>
<img src="report/fig_tiling_method.png" width="98%">
</p>

## How it works
![pipeline](report/fig_architecture.png)

| Step | Code |
|---|---|
| Slot polygons, one-off per camera (click 4 corners, or a whole row at once) | `tools/annotate_slots.py` |
| Automatic slots for top-down views with painted lines | `tools/auto_slots_topdown.py` |
| Image → 2D-map homography fitted from the slot grid (no survey needed) | `tools/fit_homography_grid.py` |
| Detectors: YOLO11 (COCO), YOLO11-OBB, SAM 3; optional 2×2 tiling + NMS | `src/detector.py` |
| Occupancy: lower part of each box (ground footprint) vs. slot, ≥ 30 % cover, hysteresis | `src/occupancy.py` |
| Pipeline: stabiliser (ORB + affine) → detect → occupancy → videos, timeline, metrics | `src/pipeline.py` |
| Live dashboard: MJPEG camera stream, SVG map, stats, chart, player controls | `web/app.py`, `web/index.html` |

## Quick start
```bash
# Python 3.12. Install PyTorch for your CUDA first, then:
pip install -r requirements.txt

# 1) PKLot (CC BY 4.0, ~4.9 GB): download https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
#    to data/raw/, then build one camera-day as a time-lapse with ground truth:
python tools/prepare_pklot.py --lot PUCPR --weather Sunny --day 2012-10-29
#    (the slot layouts with fitted homographies are already in configs/)

# 2) run the pipeline (writes outputs/pklot_pucpr/: annotated video, map animation, timeline, metrics)
python src/pipeline.py configs/pklot_pucpr.json

# 3) live dashboard -> http://127.0.0.1:8001
python web/app.py configs/pklot_pucpr.json --port 8001 --loop
#    replay a finished run without a GPU:
python web/app.py configs/pklot_pucpr.json --port 8001 --replay
```
Top-down demo: download [Pexels video 5587732](https://www.pexels.com/video/5587732/) to `data/videos/p5587732.mp4`
and use `configs/p5587732.json`. Your own camera: `tools/annotate_slots.py VIDEO configs/my_slots.json`, copy a config,
then run the pipeline.

**SAM 3 (optional)**: the weights are gated — request access to
[facebook/sam3](https://huggingface.co/facebook/sam3), run `hf auth login`, then set
`"detector": {"type": "sam3", "prompt": "car", "threshold": 0.2, "tile": true}`.

## Related projects
- [cv-cnr-multicam-parking-map](https://github.com/jiajiehsu/cv-cnr-multicam-parking-map): 9 cameras fused into one 2D
  map (CNRPark+EXT); majority vote cuts per-slot errors by 67 %.
- [cv-parking-gate-alpr](https://github.com/jiajiehsu/cv-parking-gate-alpr): entry / exit counting at a barrier gate with
  licence-plate reading (AGH Parking Database).

## Repository layout
```
src/          pipeline, detectors, occupancy, layout/homography, rendering
web/          Flask dashboard (live and --replay)
tools/        slot annotation, homography fitting, PKLot preparation, figures, slides, demo video
experiments/  scripts behind every number in RESULTS.md (sweeps, held-out runs, SAM 3 studies)
configs/      scene configs and slot layouts
report/       figures, slide deck, demo video
```

## Data and licences
- Code: **AGPL-3.0** (see [LICENSE](LICENSE)); it uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- **PKLot**: Almeida et al., *PKLot – A robust dataset for parking lot classification*, Expert Systems with
  Applications 42(11), 2015 (CC BY 4.0). Not redistributed here.
- Top-down video: [Pexels 5587732](https://www.pexels.com/video/5587732/) (Pexels licence). Not redistributed here.
- **SAM 3** weights: Meta, SAM License, gated on Hugging Face. Not redistributed here.
- Tiled inference follows the idea of SAHI (Akyon et al., ICIP 2022).

Built with the help of an AI coding assistant; experiments, results and decisions were reviewed by the author.
