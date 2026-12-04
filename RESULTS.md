# cv-parking-map — results so far (2026-11-28)

Pipeline: camera video / time-lapse -> vehicle detection -> per-slot occupancy -> 2D map (homography) ->
annotated video, map animation, live web dashboard (`web/app.py`), evaluation against ground truth.

## Data
| Scene | Source | Use |
|---|---|---|
| Top-down lot, 293 slots (auto-extracted) | Pexels video 5587732 (free licence), 1280x720, 28 s, hovering drone | live-video demo (no ground truth) |
| PUCPR lot, 100 slots, oblique surveillance camera | PKLot (CC BY 4.0), 1280x720, 5-min time-lapse | accuracy with per-slot ground truth |

PKLot protocol: detector settings / prompts / thresholds were chosen on **2012-10-29 (Sunny, 161 frames)** only and
then run **unchanged** on the held-out days **2012-10-11 (Rainy, 185 frames)** and **2012-11-08 (Cloudy, 162 frames)**.

## Detector comparison (slot accuracy, 100 slots x all frames)
| Detector | 10-29 (selection) | 10-11 Rainy | 11-08 Cloudy | Speed |
|---|---|---|---|---|
| YOLO11m COCO, default (1280, conf 0.25) | 50.1% | - | - | 12.5 fps |
| YOLO11m COCO, 1920, conf 0.1 | 96.6% | 97.6% | 97.0% | 8 fps |
| YOLO11x COCO, 1920, conf 0.1, 2x2 tiles | 99.76% | 99.36% | 99.95% | 1.2 fps |
| YOLO11-OBB (DOTA aerial) | 72.7% | - | - | 11 fps |
| SAM 3 "car", thr 0.2 | 89.1% | 89.9% | 88.6% | 1.7 fps |
| **SAM 3 "car", thr 0.2, 2x2 tiles** | **99.76%** | **99.26%** | **99.70%** | 0.45 fps |

Occupancy-rate MAE (held-out): YOLO11x tiled 0.65% / 0.08%; SAM 3 tiled 0.69% / 0.31%.

## Experiment 2: text prompts (SAM 3, selection day, no tiling)
| Prompt | thr 0.3 | thr 0.5 |
|---|---|---|
| "car" | 88.6% | 77.5% |
| "vehicle" | 87.7% | 73.5% |
| "parked car" | 69.6% | 54.1% |
thr 0.2: 89.1% (best), thr 0.1: 88.6% (empty slots start to be marked occupied).

## Experiment 3: visual exemplars (3 boxes on frame 80 = 12:58, reused on every frame)
| Variant | Slot acc | Occupied recall | Free recall |
|---|---|---|---|
| plain | 89.1% | 84.3% | 99.8% |
| +3 exemplars | 85.9% | 86.9% | 83.8% |
| tiled | 99.76% | 99.76% | 99.76% |
| tiled +3 exemplars | 92.5% | 99.8% | 76.3% |
Diagnosis: on frame 0 (06:17, lot empty) the 3 exemplar locations are EMPTY slots; with them SAM 3 returns 132 boxes
and marks 81 empty slots occupied (plain: 3 boxes, 0 false). On the full lot (frame 150) exemplars cause no errors.
A fixed-position exemplar is a statement about THAT image; in a video it turns into "empty slot" once the car leaves.
Exemplars must be re-drawn per image (as in the proposal's single-image setting), not frozen for a fixed camera.
(An earlier hypothesis - pavement inside slot-shaped boxes - was wrong: tight car boxes gave the same result.)

## Experiment 4: failure analysis (started)
- YOLO default and SAM 3 untiled: misses are distant, densely packed cars; 81% of SAM 3 misses have no box at all,
  19% a box covering < 30% of the slot -> resolution problem, solved by tiling for both detectors.
- Viewpoint decides the model: COCO YOLO finds 0 cars top-down (Pexels), the aerial OBB model is worse oblique.
- Label noise: on the Rainy day, ground truth drops 69 -> 46/44/36 occupied at 15:41-15:51 and returns to 70 at
  15:56, while the images show no change. These 3 frames hold 71% of YOLO11x-tiled slot errors (62% for SAM 3
  tiled); without them Rainy accuracy is 99.81% (YOLO) / 99.72% (SAM 3).
- Still to do: night / heavy rain frames, scooters (needs the campus footage).

## Report material (`report/`)
- `dashboard_demo.mp4` (20 s, 30 fps, frame-exact fast-forward from `web/app.py --replay`: PKLot whole day ~x5000 + one pause, drone x3; tools/make_demo_video_ff.py; live-speed 67 s recording kept as `dashboard_demo_full67s.mp4`): browser recording of the web dashboard — PKLot with pause /
  resume / seek, then the drone video; built by `tools/make_demo_video.py` from captures in `report/rec/`.
  Embedded as slide 6 of the deck (poster `dashboard_demo_poster.jpg`).
- `CV_parking_map_results.pptx` (12 slides, English, built by `tools/make_slides.py`); slide 3 = tiling method
- `fig_tiling_method.png` (`tools/make_tiling_figure.py`): tiling = 4 crops of 60% W/H (768x432, 20% overlap) at the
  corners + full frame, boxes shifted back, NMS IoU 0.5; same code for YOLO and SAM 3. SAM 3 input is 1008x1008
  (checked in Sam3Processor), so a 35-px far car becomes ~28 px whole-frame vs ~46 px per tile (x1.67). Cf. SAHI
  (Akyon et al., ICIP 2022).
- `fig_architecture.png` (`architecture.mmd`), `fig_accuracy_speed.png`, `fig_prompts.png`, `fig_heldout_curves.png`,
  `fig_tiling.jpg`, `fig_exemplars.jpg`, `fig_viewpoint.jpg` (all from `tools/make_figures.py`)

## Outputs
- `outputs/p5587732/` top-down demo: demo_side_by_side.mp4, map.gif, dashboard.png
- `outputs/pklot_pucpr/` oblique demo (YOLO11x tiled): demo_side_by_side.mp4, map.gif, occupancy_curve.png, dashboard.png
- `outputs/sweep_pucpr.json`, `outputs/heldout_pucpr.json`, `outputs/sam3_pucpr.json` raw numbers
