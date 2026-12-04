"""Parking-slot layout: slot polygons in camera-image coordinates plus an optional image->2D-map homography.

JSON format (configs/<scene>_slots.json):
{
  "image_size": [W, H],
  "slots": [{"id": 1, "polygon": [[x, y], ...]}, ...],          # image pixels, >= 3 points
  "homography": {                                               # optional; needed for the 2D map
    "image_points": [[x, y] x4],    # 4 ground points in the camera image
    "map_points":   [[X, Y] x4],    # the same 4 points on the 2D map (map pixels; e.g. 1 px = 5 cm)
    "map_size":     [MW, MH]
  }
}
"""
import json
import numpy as np
import cv2


class Layout:
    def __init__(self, data):
        self.data = data
        self.image_size = tuple(data["image_size"])
        self.slots = [{"id": s["id"], "polygon": np.asarray(s["polygon"], np.float32)} for s in data["slots"]]
        self.ids = [s["id"] for s in self.slots]
        h = data.get("homography")
        self.H = None
        self.map_size = None
        if h:
            self.H = cv2.getPerspectiveTransform(np.float32(h["image_points"]), np.float32(h["map_points"]))
            self.map_size = tuple(int(v) for v in h["map_size"])

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1)

    def to_map(self, pts):
        """Project image points (N,2) onto the 2D map with the homography."""
        if self.H is None:
            raise ValueError("layout has no homography; add one with tools/annotate_slots.py")
        p = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H).reshape(-1, 2)

    def map_polygons(self):
        g = (self.data.get("homography") or {}).get("grid_rects")
        if g:  # schematic map fitted from the slot grid: clean rectangles
            return {s["id"]: np.float32(g[str(s["id"])]) for s in self.slots}
        return {s["id"]: self.to_map(s["polygon"]) for s in self.slots}

    def slot_masks(self, scale=0.5):
        """Rasterised slot masks (for overlap computation) at a reduced resolution."""
        W, H = self.image_size
        w, h = int(W * scale), int(H * scale)
        masks = np.zeros((len(self.slots), h, w), np.uint8)
        for i, s in enumerate(self.slots):
            cv2.fillPoly(masks[i], [np.round(s["polygon"] * scale).astype(np.int32)], 1)
        return masks, scale
