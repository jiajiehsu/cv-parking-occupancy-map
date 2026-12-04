"""Vehicle detectors behind one interface: detect(frame_bgr) -> array (N, 5) of [x1, y1, x2, y2, score].

- YoloDetector: COCO-pretrained Ultralytics YOLO, no fine-tuning (class 2 = car, 3 = motorcycle).
- Sam3Detector: placeholder for the text-prompted SAM 3 comparison. SAM 3 weights are gated on Hugging Face
  (request access + accept the licence with your own account); once downloaded, implement detect() here.
"""
import numpy as np

COCO = {"car": 2, "motorcycle": 3, "bus": 5, "truck": 7, "bicycle": 1}


class YoloDetector:
    def __init__(self, weights="yolo11m.pt", classes=("car",), conf=0.25, imgsz=1280, device=None, tile=False):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.cls = [COCO[c] if isinstance(c, str) else int(c) for c in classes]
        self.conf, self.imgsz, self.device, self.tile = conf, imgsz, device, tile
        self.name = "yolo:%s:%s" % (weights, "+".join(map(str, classes)))

    def _run(self, img):
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, classes=self.cls, device=self.device, verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return np.zeros((0, 5), np.float32)
        return np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], 1).astype(np.float32)

    def detect(self, frame):
        if not self.tile:
            return self._run(frame)
        # 2x2 overlapping tiles + full frame: helps small, distant vehicles (e.g. dense scooter rows)
        H, W = frame.shape[:2]
        out = [self._run(frame)]
        th, tw = int(H * 0.6), int(W * 0.6)
        for y0 in (0, H - th):
            for x0 in (0, W - tw):
                d = self._run(frame[y0:y0 + th, x0:x0 + tw])
                d[:, [0, 2]] += x0
                d[:, [1, 3]] += y0
                out.append(d)
        return nms(np.concatenate(out), 0.5)


def nms(d, thr):
    if len(d) == 0:
        return d
    order = d[:, 4].argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(d[i, 0], d[order[1:], 0]); yy1 = np.maximum(d[i, 1], d[order[1:], 1])
        xx2 = np.minimum(d[i, 2], d[order[1:], 2]); yy2 = np.minimum(d[i, 3], d[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda k: (d[k, 2] - d[k, 0]) * (d[k, 3] - d[k, 1])
        iou = inter / (area(i) + area(order[1:]) - inter + 1e-9)
        order = order[1:][iou < thr]
    return d[keep]


class YoloObbDetector:
    """Ultralytics YOLO-OBB trained on DOTA aerial imagery: needed for top-down (drone) views, where COCO models
    see almost no cars. Returns the axis-aligned box of each oriented box."""
    def __init__(self, weights="yolo11m-obb.pt", classes=("small vehicle", "large vehicle"), conf=0.25, imgsz=1280, device=None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        names = self.model.names
        self.cls = [k for k, v in names.items() if v in classes]
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.name = "yolo-obb:%s" % weights

    def detect(self, frame):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=self.cls, device=self.device, verbose=False)[0]
        o = r.obb
        if o is None or len(o) == 0:
            return np.zeros((0, 5), np.float32)
        return np.concatenate([o.xyxy.cpu().numpy(), o.conf.cpu().numpy()[:, None]], 1).astype(np.float32)


class Sam3Detector:
    """SAM 3 (Segment Anything with Concepts), text-prompted, via Hugging Face transformers (facebook/sam3; gated -
    needs an approved account and `hf auth login`). Every instance mask matching the prompt becomes one detection
    (its bounding box + score). Optional visual exemplars: `exemplar_boxes` = [[x1,y1,x2,y2], ...] (positive)."""
    def __init__(self, prompt="car", threshold=0.4, mask_threshold=0.5, model_id="facebook/sam3", device="cuda",
                 dtype="bfloat16", exemplar_boxes=None, max_side=None, tile=False, **kw):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        self.dt = getattr(torch, dtype)
        self.model = Sam3Model.from_pretrained(model_id, torch_dtype=self.dt).to(device).eval()
        self.proc = Sam3Processor.from_pretrained(model_id)
        self.prompt, self.thr, self.mthr, self.device = prompt, threshold, mask_threshold, device
        self.exemplars, self.max_side, self.tile = exemplar_boxes, max_side, tile
        self.name = "sam3:'%s'%s" % (prompt, "+%d exemplars" % len(exemplar_boxes) if exemplar_boxes else "")
        self.last_masks = None

    def detect(self, frame):
        if not getattr(self, "tile", False):
            return self._detect(frame)
        H, W = frame.shape[:2]
        out = [self._detect(frame)]
        th, tw = int(H * 0.6), int(W * 0.6)
        for y0 in (0, H - th):
            for x0 in (0, W - tw):
                d = self._detect(frame[y0:y0 + th, x0:x0 + tw], (x0, y0))
                d[:, [0, 2]] += x0
                d[:, [1, 3]] += y0
                out.append(d)
        return nms(np.concatenate(out), 0.5)

    def _detect(self, frame, offset=(0, 0)):
        import cv2
        from PIL import Image
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        kw = {}
        if self.exemplars:
            ex = [[x1 - offset[0], y1 - offset[1], x2 - offset[0], y2 - offset[1]] for x1, y1, x2, y2 in self.exemplars]
            h, w = frame.shape[:2]
            ex = [b for b in ex if b[0] >= 0 and b[1] >= 0 and b[2] <= w and b[3] <= h]  # exemplars inside this tile
            if ex:
                kw = {"input_boxes": [ex], "input_boxes_labels": [[1] * len(ex)]}
        inp = self.proc(images=img, text=self.prompt, return_tensors="pt", **kw).to(self.device)
        for k, v in inp.items():
            if hasattr(v, "dtype") and v.dtype.is_floating_point:
                inp[k] = v.to(self.dt)
        with self.torch.inference_mode():
            out = self.model(**inp)
        r = self.proc.post_process_instance_segmentation(out, threshold=self.thr, mask_threshold=self.mthr,
                                                         target_sizes=inp.get("original_sizes").tolist())[0]
        boxes = r["boxes"].float().cpu().numpy() if len(r["boxes"]) else np.zeros((0, 4), np.float32)
        scores = r["scores"].float().cpu().numpy() if len(r["scores"]) else np.zeros((0,), np.float32)
        self.last_masks = r.get("masks")
        return np.concatenate([boxes, scores[:, None]], 1).astype(np.float32) if len(boxes) else np.zeros((0, 5), np.float32)


def build(cfg):
    kind = cfg.get("type", "yolo")
    if kind == "yolo":
        return YoloDetector(cfg.get("weights", "yolo11m.pt"), cfg.get("classes", ["car"]), cfg.get("conf", 0.25),
                            cfg.get("imgsz", 1280), cfg.get("device"), cfg.get("tile", False))
    if kind == "yolo-obb":
        return YoloObbDetector(cfg.get("weights", "yolo11m-obb.pt"), cfg.get("classes", ["small vehicle", "large vehicle"]),
                               cfg.get("conf", 0.25), cfg.get("imgsz", 1280), cfg.get("device"))
    if kind == "sam3":
        c = dict(cfg); c.pop("type")
        return Sam3Detector(**c)
    raise ValueError(kind)
