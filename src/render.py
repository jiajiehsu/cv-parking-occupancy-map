"""Drawing: camera overlay and the top-down 2D occupancy map."""
import numpy as np
import cv2

GREEN, RED, GREY = (60, 180, 75), (40, 40, 220), (150, 150, 150)


def draw_camera(frame, layout, occ, boxes=None, title=None):
    img = frame.copy()
    over = img.copy()
    for s, o in zip(layout.slots, occ):
        cv2.fillPoly(over, [s["polygon"].astype(np.int32)], RED if o else GREEN)
    img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
    for s, o in zip(layout.slots, occ):
        p = s["polygon"].astype(np.int32)
        cv2.polylines(img, [p], True, RED if o else GREEN, 2)
    if boxes is not None:
        for x1, y1, x2, y2, sc in boxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 200, 0), 1)
    _banner(img, title or "", occ)
    return img


def _banner(img, title, occ):
    n, k = len(occ), int(np.sum(occ))
    txt = "%s  occupied %d/%d (%.0f%%)  free %d" % (title, k, n, 100.0 * k / max(n, 1), n - k)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


class MapRenderer:
    def __init__(self, layout, margin=40, max_side=900):
        self.layout = layout
        polys = layout.map_polygons()
        allp = np.concatenate(list(polys.values()))
        lo, hi = allp.min(0), allp.max(0)
        s = (max_side - 2 * margin) / max(hi - lo)
        self.polys = {k: (v - lo) * s + margin for k, v in polys.items()}
        size = ((hi - lo) * s + 2 * margin).astype(int)
        self.W, self.H = int(size[0]), int(size[1]) + 40
        for k in self.polys:
            self.polys[k][:, 1] += 40

    def render(self, occ, title="2D map"):
        img = np.full((self.H, self.W, 3), 235, np.uint8)
        for s, o in zip(self.layout.slots, occ):
            p = self.polys[s["id"]].astype(np.int32)
            cv2.fillPoly(img, [p], RED if o else GREEN)
            cv2.polylines(img, [p], True, (60, 60, 60), 1, cv2.LINE_AA)
            c = p.mean(0).astype(int)
            cv2.putText(img, str(s["id"]), (int(c[0]) - 8, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 255), 1, cv2.LINE_AA)
        _banner(img, title, occ)
        return img

    def svg_polygons(self):
        return [{"id": s["id"], "points": self.polys[s["id"]].round(1).tolist()} for s in self.layout.slots]


def side_by_side(a, b, height=540):
    ra = cv2.resize(a, (int(a.shape[1] * height / a.shape[0]), height))
    rb = cv2.resize(b, (int(b.shape[1] * height / b.shape[0]), height))
    return np.concatenate([ra, rb], 1)
