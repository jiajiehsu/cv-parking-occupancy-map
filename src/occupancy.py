"""Slot occupancy from vehicle boxes.

Each detected box is reduced to its ground footprint (the lower part of the box, where the vehicle touches the
ground; the upper part overlaps the slots behind it in a perspective view). The footprint is assigned to the slot it
covers most; a slot is occupied when its assigned footprint covers at least `min_cover` of the slot area.
A per-slot hysteresis (`switch_frames`) suppresses one-frame flicker in video.
"""
import numpy as np


class OccupancyEstimator:
    def __init__(self, layout, footprint=0.5, min_cover=0.25, switch_frames=1, scale=0.5):
        self.layout = layout
        self.masks, self.scale = layout.slot_masks(scale)
        self.area = self.masks.reshape(len(self.masks), -1).sum(1).astype(np.float32) + 1e-6
        self.footprint, self.min_cover, self.k = footprint, min_cover, switch_frames
        self.state = np.zeros(len(self.masks), bool)
        self.pending = np.zeros(len(self.masks), int)

    def raw(self, boxes):
        n = len(self.masks)
        cover = np.zeros(n, np.float32)
        owner = np.full(n, -1)
        h, w = self.masks.shape[1:]
        for j, (x1, y1, x2, y2, _) in enumerate(boxes):
            fy1 = y2 - self.footprint * (y2 - y1)
            a, b = int(max(0, fy1 * self.scale)), int(min(h, y2 * self.scale) + 1)
            c, d = int(max(0, x1 * self.scale)), int(min(w, x2 * self.scale) + 1)
            if b <= a or d <= c:
                continue
            ov = self.masks[:, a:b, c:d].reshape(n, -1).sum(1) / self.area
            i = int(ov.argmax())
            if ov[i] > cover[i]:
                cover[i], owner[i] = ov[i], j
        return cover >= self.min_cover, cover, owner

    def update(self, boxes):
        occ, cover, owner = self.raw(boxes)
        if self.k <= 1 or not getattr(self, "_init", False):
            self.state = occ.copy(); self._init = True
        else:
            diff = occ != self.state
            self.pending = np.where(diff, self.pending + 1, 0)
            flip = self.pending >= self.k
            self.state = np.where(flip, occ, self.state)
            self.pending[flip] = 0
        return self.state.copy(), cover, owner
