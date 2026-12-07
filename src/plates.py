"""License-plate reading per tracked vehicle (used by experiments/gate_count.py --plates).

Each frame (every `every` frames) the vehicle crop of every track is passed to fast-alpr (MIT):
YOLOv9 plate detector (open-image-models) + CCT plate OCR (fast-plate-ocr, global model). One track gives many
noisy reads; the final plate is a confidence-weighted vote: first the most supported length, then a
per-character vote among the reads of that length."""
import collections
import numpy as np


class PlateReader:
    def __init__(self, detector_model="yolo-v9-s-608-license-plate-end2end", ocr_model="cct-s-v2-global-model",
                 det_conf=0.4, min_char_conf=0.0, every=3, min_width=120, max_reads=15):
        from fast_alpr import ALPR
        prov = ["CPUExecutionProvider"]   # CPU: small models (~0.1-0.3 s/crop); this onnxruntime build lacks CUDA 13 libs
        self.alpr = ALPR(detector_model=detector_model, ocr_model=ocr_model, detector_conf_thresh=det_conf,
                         detector_providers=prov, ocr_providers=prov)
        self.every, self.min_char_conf, self.min_width, self.max_reads = every, min_char_conf, min_width, max_reads
        import onnxruntime; onnxruntime.set_default_logger_severity(3)
        self.reads = collections.defaultdict(list)           # track id -> [(text, per-char confidences, frame)]

    def update(self, frame, tid, box, i):
        if i % self.every or len(self.reads[tid]) >= self.max_reads: return None   # enough reads for the vote
        x1, y1, x2, y2 = (int(v) for v in box); h, w = frame.shape[:2]
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0 or crop.shape[1] < self.min_width: return None   # far / small vehicles: plate unreadable
        best = None
        for r in self.alpr.predict(crop):
            if r.ocr is None or not r.ocr.text: continue
            txt = r.ocr.text.replace("_", "").strip().upper()
            conf = r.ocr.confidence if isinstance(r.ocr.confidence, list) else [r.ocr.confidence] * len(r.ocr.text)
            conf = [float(c) for c, ch in zip(conf, r.ocr.text) if ch != "_"]
            if len(txt) < 4: continue
            if best is None or np.mean(conf) > np.mean(best[1]): best = (txt, conf)
        if best:
            self.reads[tid].append((best[0], best[1], i))
        return best

    def plate(self, tid):
        """Voted plate for a track: (text, n_reads, mean confidence) or (None, 0, 0)."""
        R = self.reads.get(tid, [])
        if not R: return None, 0, 0.0
        by_len = collections.defaultdict(float)
        for t, c, _ in R: by_len[len(t)] += float(np.mean(c))
        L = max(by_len, key=by_len.get)
        sel = [(t, c) for t, c, _ in R if len(t) == L]
        out, confs = [], []
        for k in range(L):
            votes = collections.defaultdict(float)
            for t, c in sel: votes[t[k]] += c[k] if k < len(c) else 0.5
            ch = max(votes, key=votes.get); out.append(ch); confs.append(votes[ch] / sum(votes.values()))
        return "".join(out), len(R), float(np.mean(confs))
