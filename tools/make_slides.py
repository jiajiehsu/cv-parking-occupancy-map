"""Build report/CV_parking_map_results.pptx (16:9) from report/fig_* and outputs."""
import json
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
R = "report/"
p = Presentation(); p.slide_width, p.slide_height = Inches(13.333), Inches(7.5)
BL = p.slide_layouts[6]
def slide(title, notes=""):
    s = p.slides.add_slide(BL)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.9)).text_frame
    tb.text = title; tb.paragraphs[0].runs[0].font.size = Pt(30); tb.paragraphs[0].runs[0].font.bold = True
    tb.paragraphs[0].runs[0].font.color.rgb = RGBColor(0x1f, 0x3a, 0x5f)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s
def bullets(s, items, x, y, w, h, size=18):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame; tf.word_wrap = True
    for i, t in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        lvl = 1 if t.startswith("  ") else 0
        para.text = ("– " if lvl else "• ") + t.strip(); para.level = lvl
        para.runs[0].font.size = Pt(size - 3 * lvl); para.space_after = Pt(6)
def table(s, rows, x, y, w, colw=None, size=14, bold_row=None):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.4 * len(rows))).table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v)
            for para in c.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(size); run.font.bold = (i == 0 or i == bold_row)
    if colw:
        for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)
def img(s, path, x, y, w=None, h=None):
    s.shapes.add_picture(R + path if not path.startswith("outputs") else path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)

s = slide("Video → 2D Parking Map: Real-time Slot Occupancy")
bullets(s, ["Group 1 · CV Term Project", "Detect vehicles in a parking-lot camera, decide occupied / free per slot, project the slots onto a 2D map",
            "Detectors compared: YOLO11 (COCO / aerial OBB) vs SAM 3 (text prompt, zero-shot)",
            "Evaluated on PKLot (per-slot ground truth), settings frozen on one day and tested on two unseen days"], 0.6, 1.6, 12, 4, 22)

s = slide("System pipeline", "One-off setup per camera: draw slot polygons (or auto-extract from painted lines) and a homography. Then every frame: stabilise, detect, assign each box's ground footprint to the slot it covers most (>=30%), smooth with hysteresis, render.")
img(s, "fig_architecture.png", 0.5, 1.3, w=12.3)

s = slide("Method: tiled inference for small, distant vehicles",
          "Detectors resize the whole frame to a fixed input (SAM 3: 1008x1008), so a 35-px far-row car shrinks to ~28 px and is often missed. "
          "Tiling = run the detector on 4 overlapping crops (60% of W/H each, 20% overlap) plus the full frame, shift boxes back to frame coordinates, "
          "remove duplicates with NMS (IoU>0.5). Same code for YOLO and SAM 3 (src/detector.py). Related to SAHI, Akyon et al., ICIP 2022.")
img(s, "fig_tiling_method.png", 1.4, 1.0, w=10.5)
bullets(s, ["1) 4 crops 768×432 at the corners + full frame = 5 passes   2) shift boxes by the crop origin   3) NMS (IoU > 0.5) merges duplicates",
            "Overlap keeps every car whole in at least one crop; the full-frame pass keeps large, near cars",
            "Effect (selection day): SAM 3 89.1% → 99.76%, YOLO 96.6% → 99.76%.  Cost: 5 passes, ≈ 3–4× slower (SAM 3 1.7 → 0.45 fps)",
            "Related: SAHI – Slicing Aided Hyper Inference (Akyon et al., ICIP 2022)"], 0.5, 5.35, 12.3, 2.1, 14)

s = slide("Data & protocol")
table(s, [["Scene", "Source", "Slots", "Frames", "Ground truth"],
          ["Top-down lot (drone)", "Pexels 5587732", "293 (auto-extracted)", "849 (28 s video)", "no – qualitative demo"],
          ["PUCPR oblique CCTV, Sunny 10-29", "PKLot (CC BY 4.0)", "100", "161 (06:17–19:38)", "yes – selection day"],
          ["PUCPR, Rainy 10-11", "PKLot", "100", "185", "yes – held-out"],
          ["PUCPR, Cloudy 11-08", "PKLot", "100", "162", "yes – held-out"]], 0.5, 1.4, 12.3, size=15)
bullets(s, ["All prompts / thresholds / resolutions chosen on the Sunny day only, then run unchanged on Rainy and Cloudy",
            "Metrics: slot accuracy, occupied / free recall, occupancy-rate MAE, frames per second (RTX 4060 Ti 8 GB)"], 0.6, 4.2, 12, 2, 18)

s = slide("Outputs: annotated camera view + 2D map + live dashboard")
img(s, "outputs/pklot_pucpr/first_map.png" if False else "outputs/pklot_pucpr/dashboard.png", 0.4, 1.3, w=8.0)
bullets(s, ["Red = occupied, green = free", "Map is a rectified top-down layout (homography fitted from the slot grid, median error 0.46 m)",
            "Dashboard: MJPEG stream + SVG map + free-slot count, refreshed every frame"], 8.4, 1.6, 4.6, 5, 16)

s = slide("Live demo (dashboard, 20 s fast-forward)", "Recording of the web dashboard (web/app.py) in a browser: PKLot time-lapse with pause / resume / seek, then the drone video. Click the video to play in slideshow mode.")
s.shapes.add_movie("report/dashboard_demo.mp4", Inches(1.2), Inches(1.15), Inches(10.93), Inches(6.15),
                   poster_frame_image="report/dashboard_demo_poster.jpg", mime_type="video/mp4")

s = slide("Exp. 1 – Detector comparison (held-out days)")
img(s, "fig_accuracy_speed.png", 0.3, 1.2, w=7.2)
table(s, [["Detector", "Rainy", "Cloudy", "fps"],
          ["YOLO11x, 2×2 tiles", "99.4%", "99.95%", "1.2"],
          ["SAM 3 'car', 2×2 tiles", "99.3%", "99.7%", "0.45"],
          ["YOLO11m 1920 (real-time)", "97.6%", "97.0%", "8"],
          ["SAM 3 'car', whole frame", "89.9%", "88.6%", "1.4"],
          ["YOLO11m default*", "50.1%", "–", "12.5"]], 7.7, 1.4, 5.3, size=13)
bullets(s, ["*selection day", "With tiling, zero-shot SAM 3 matches a COCO-trained YOLO; cost: ~3× slower"], 7.7, 5.5, 5.3, 2, 15)

s = slide("Exp. 2 – SAM 3 text prompts")
img(s, "fig_prompts.png", 0.4, 1.3, w=7.4)
bullets(s, ["Simplest noun wins: \"car\" > \"vehicle\" >> \"parked car\"", "Adding \"parked\" halves recall (56% at thr 0.3)",
            "Lower threshold helps (0.2 best: 89.1%); 0.1 starts marking empty slots occupied", "Hypothesis: SAM 3 scores distant small cars low → resolution, see failure analysis"], 8.0, 1.6, 5, 5, 16)

s = slide("Exp. 3 – Visual exemplars on a fixed camera")
img(s, "fig_exemplars.jpg", 0.3, 1.2, w=12.7)
bullets(s, ["3 exemplar boxes drawn on 12:58 (white), reused on every frame. At 06:17 those slots are empty → SAM 3 now looks for empty slots: 81 false 'occupied' (prompt only: 0)",
            "Selection day: tiled 99.8% → tiled + exemplars 92.5% (free recall 76%). Tight car boxes = same result",
            "Lesson: exemplars describe one image; in video they must be re-drawn per frame, not frozen"], 0.5, 5.0, 12.3, 2.4, 15)

s = slide("Exp. 4 – Failure analysis (1): resolution")
img(s, "fig_tiling.jpg", 0.3, 1.2, w=12.7)
bullets(s, ["Yellow = missed car. Whole-frame SAM 3 misses distant, densely packed cars: 81% of misses have no box at all",
            "Fix: 2×2 overlapping tiles + full frame + NMS → 16 misses → 0 on this frame; 89% → 99.8% overall (same trick lifted YOLO 96.6% → 99.8%)"], 0.5, 5.0, 12.3, 2.4, 15)

s = slide("Exp. 4 – Failure analysis (2): viewpoint & label noise")
img(s, "fig_viewpoint.jpg", 0.3, 1.2, w=12.7)
bullets(s, ["Top-down: COCO YOLO finds 0 vehicles, aerial OBB model 285 → viewpoint decides the model (OBB is only 72.7% on the oblique camera)",
            "Rainy day: 71% of YOLO's slot errors come from 3 frames (15:41–15:51) where ground truth drops 69 → 36 cars and back, while the images show no change → likely label noise; without them 99.8%"], 0.5, 5.0, 12.3, 2.4, 15)

s = slide("Held-out days: occupancy over the day")
img(s, "fig_heldout_curves.png", 0.3, 1.3, w=12.7)
bullets(s, ["Both tiled detectors follow ground truth over a whole day; rate MAE 0.65% / 0.08% (YOLO), 0.69% / 0.31% (SAM 3)",
            "The dip at ~frame 153 (Rainy) is in the labels, not in the images"], 0.5, 5.6, 12.3, 1.6, 16)

s = slide("Conclusions & next steps")
bullets(s, ["Video → 2D map works end-to-end; ≥99.3% slot accuracy on unseen days with frozen settings",
            "Resolution, not the model, was the bottleneck: tiling fixes both YOLO and SAM 3",
            "SAM 3 = zero-shot equal of YOLO on cars at 1/3 speed → attractive for classes COCO covers poorly (dense scooters)",
            "Practical split: accurate tiled model every few minutes, YOLO11m (97%, 8 fps) for live streaming",
            "Next: campus scooter footage (dense motorcycles, night, rain), PKLot UFPR04/05 cross-camera check"], 0.6, 1.5, 12, 5.5, 20)
p.save(R + "CV_parking_map_results.pptx"); print("saved", len(p.slides.__iter__.__self__._sldIdLst), "slides")
