"""Side-profile matching (90° photo).

On a true profile a face landmarker cannot see half of the face, but the
outline is very informative: forehead slope, nose bridge and tip, lips, chin
and the line under the chin. We take the front edge of the person's
silhouette in the photo and compare it with the front edge of every game head
rendered exactly from the side.

Coordinates: image pixels, y down; curves are stored with the face pointing
LEFT (photos facing right are mirrored), so "more forward" = smaller x.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

from .landmarks import CACHE_DIR

SEG_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
           "selfie_segmenter/float16/latest/selfie_segmenter.tflite")
PROFILE_YAW = 90.0      # render yaw that shows the face pointing left
PROFILE_SIZE = 512


# ── segmentation ────────────────────────────────────────────────────────────
class Segmenter:
    """Person mask from a photo: MediaPipe selfie segmenter, else GrabCut."""

    def __init__(self):
        self.kind = None
        try:
            import mediapipe as mp
            self.mp = mp
            if hasattr(mp, "solutions") and os.environ.get("SCFM_BACKEND") != "tasks":
                self.legacy = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
                self.kind = "legacy"
            else:
                from mediapipe.tasks import python as mpt
                from mediapipe.tasks.python import vision
                path = CACHE_DIR / "selfie_segmenter.tflite"
                if not path.exists():
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    urllib.request.urlretrieve(SEG_URL, path)
                opts = vision.ImageSegmenterOptions(
                    base_options=mpt.BaseOptions(model_asset_path=str(path)),
                    output_confidence_masks=True)
                self.tasks = vision.ImageSegmenter.create_from_options(opts)
                self.kind = "tasks"
        except Exception:
            self.kind = None

    def mask(self, rgb: np.ndarray) -> np.ndarray:
        rgb = np.ascontiguousarray(rgb[..., :3])
        conf = None
        if self.kind == "legacy":
            conf = self.legacy.process(rgb).segmentation_mask
        elif self.kind == "tasks":
            res = self.tasks.segment(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
            conf = res.confidence_masks[0].numpy_view()
            if conf.ndim == 3:
                conf = conf[..., 0]
        if conf is not None:
            m = cv2.resize(conf.astype(np.float32), (rgb.shape[1], rgb.shape[0])) > 0.5
        else:
            m = _grabcut(rgb)
        return _largest(m)


def _grabcut(rgb):
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * .04), int(h * .02), int(w * .92), int(h * .97))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))


def _largest(m: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1:
        return m.astype(bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = lab == k
    # Fill holes (eyes, strap gaps) so the edge is the outer outline. Pad with
    # a background border first: the person usually touches the bottom edge,
    # which would otherwise cut the background into "holes".
    pad = np.pad(~out, 1, constant_values=True).astype(np.uint8)
    ff = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    cv2.floodFill(pad, ff, (0, 0), 0)
    return out | pad[1:-1, 1:-1].astype(bool)


# ── curves ──────────────────────────────────────────────────────────────────
def front_edge(mask: np.ndarray, side: str = "left") -> np.ndarray:
    """(H,) x of the outline on one side per row (NaN where the row is empty)."""
    h, w = mask.shape
    xs = np.full(h, np.nan)
    rows = np.nonzero(mask.any(1))[0]
    if side == "left":
        xs[rows] = mask[rows].argmax(1)
    else:
        xs[rows] = w - 1 - mask[rows, ::-1].argmax(1)
    return xs


def head_curve(parts, cam, center, radius) -> np.ndarray:
    """Front edge of a game head rendered from the side (face to the left)."""
    from .render import BG, render
    skin = [p for p in parts if p.kind == "skin"]
    img = render(skin, cam, PROFILE_YAW, size=PROFILE_SIZE, center=center, radius=radius * 1.25)
    mask = np.abs(img.astype(int) - np.array(BG)).sum(2) > 24
    return front_edge(mask, "left")


@dataclass
class Landmarks:
    """Key points on a profile curve (row indices)."""
    nose: int
    nasion: int
    subnasale: int
    chin: int


def curve_points(curve: np.ndarray, scale: float) -> Landmarks | None:
    """Find nose tip, nasion, subnasale and chin on a face-left curve.

    `scale` ~ head radius in pixels; searches are relative to it.
    """
    ys = np.nonzero(np.isfinite(curve))[0]
    if len(ys) < 20:
        return None
    top, bottom = ys[0], ys[-1]
    upper = ys[(ys > top + 0.25 * scale) & (ys < top + 1.25 * scale)]
    if len(upper) == 0:
        return None
    nose = int(upper[np.nanargmin(curve[upper])])

    def extreme(lo, hi, fn):
        r = np.arange(max(lo, top), min(hi, bottom))
        r = r[np.isfinite(curve[r])]
        return int(r[fn(curve[r])]) if len(r) else None
    nasion = extreme(int(nose - 0.4 * scale), int(nose - 0.04 * scale), np.argmax)
    sub = extreme(int(nose + 0.02 * scale), int(nose + 0.2 * scale), np.argmax)
    if nasion is None or sub is None:
        return None
    chin = extreme(int(sub + 0.15 * scale), int(sub + 0.6 * scale), np.argmin)
    if chin is None:
        return None
    return Landmarks(nose, nasion, sub, chin)


SEGMENTS = ("Crown", "Nose", "Mouth", "Jaw")


def segment_rows(lm: Landmarks, scale: float, n: int) -> dict[str, np.ndarray]:
    """Rows of the reference curve that belong to each face part."""
    r = np.arange(n)
    return {
        "Crown": r[(r >= lm.nasion - 0.45 * scale) & (r < lm.nasion)],
        "Nose": r[(r >= lm.nasion) & (r < lm.subnasale)],
        "Mouth": r[(r >= lm.subnasale) & (r < lm.chin - 0.06 * scale)],
        "Jaw": r[(r >= lm.chin - 0.06 * scale) & (r <= lm.chin + 0.22 * scale)],
    }


# ── photo → reference frame ─────────────────────────────────────────────────
@dataclass
class PhotoProfile:
    points: np.ndarray       # (N, 2) front-edge points, face to the left
    flipped: bool
    nose: tuple              # nose tip (x, y) in the oriented photo
    mask_shape: tuple


def _edge_points(mask, side):
    xs = front_edge(mask, side)
    ys = np.nonzero(np.isfinite(xs))[0]
    pts = np.stack([xs[ys], ys], 1).astype(float)
    if side == "right":
        pts[:, 0] = mask.shape[1] - 1 - pts[:, 0]
    return pts


def _candidates(pts, h):
    """Likely nose tips: forward-most points of local bumps in the upper part."""
    x, y = pts[:, 0], pts[:, 1]
    top = y.min()
    sel = y < top + 0.6 * (y.max() - top)
    out = []
    win = max(3, int(0.03 * h))
    for i in np.nonzero(sel)[0]:
        lo, hi = max(0, i - win), min(len(x), i + win + 1)
        if x[i] == x[lo:hi].min() and x[i] < x[lo:hi].mean() - 0.004 * h:
            out.append(i)
    out.sort(key=lambda i: x[i])
    return out[:4]


class ProfileAligner:
    """Similarity alignment of a photo profile to a reference curve."""

    def __init__(self, ref_curve: np.ndarray, scale: float, rows: np.ndarray):
        self.ref = ref_curve
        self.scale = scale
        self.rows = rows                      # window rows used for matching
        h = len(ref_curve)
        img = np.full((h, PROFILE_SIZE * 2), 255, np.uint8)
        ys = rows[np.isfinite(ref_curve[rows])]
        pts = np.stack([ref_curve[ys] + PROFILE_SIZE // 2, ys], 1).astype(np.int32)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, 0, 1)
        self.dt = cv2.distanceTransform(img, cv2.DIST_L2, 3)
        self.ref_nose = (float(np.nanmin(ref_curve[ys])), float(ys[np.nanargmin(ref_curve[ys])]))
        self.lo, self.hi = ys.min(), ys.max()

    def cost(self, pts, s, th, anchor):
        c, sn = np.cos(th), np.sin(th)
        d = (pts - anchor) * s
        q = np.stack([d[:, 0] * c - d[:, 1] * sn, d[:, 0] * sn + d[:, 1] * c], 1) + self.ref_nose
        keep = (q[:, 1] >= self.lo) & (q[:, 1] <= self.hi)
        if keep.sum() < 0.5 * (self.hi - self.lo):
            return np.inf, q
        xi = np.clip((q[keep, 0] + PROFILE_SIZE // 2).astype(int), 0, self.dt.shape[1] - 1)
        yi = np.clip(q[keep, 1].astype(int), 0, self.dt.shape[0] - 1)
        return float(np.mean(np.minimum(self.dt[yi, xi], 0.15 * self.scale))), q

    def search(self, pts, anchor, s0=None, th0=0.0, fine=False):
        if s0 is None:
            ss = np.geomspace(0.25, 4.0, 49)
        else:
            ss = s0 * np.geomspace(0.9, 1.11, 9 if fine else 15)
        ths = np.radians(np.arange(-15, 15.1, 2.5)) if not fine else th0 + np.radians(np.arange(-3, 3.1, 1))
        best = (np.inf, None, None)
        for s in ss:
            for th in ths:
                c, _ = self.cost(pts, s, th, anchor)
                if c < best[0]:
                    best = (c, s, th)
        return best

    def resample(self, pts, s, th, anchor) -> np.ndarray:
        """Photo curve x on the reference rows (NaN where missing)."""
        _, q = self.cost(pts, s, th, anchor)
        out = np.full(len(self.ref), np.nan)
        order = np.argsort(q[:, 1])
        qy, qx = q[order, 1], q[order, 0]
        ok = (self.rows >= qy.min()) & (self.rows <= qy.max())
        out[self.rows[ok]] = np.interp(self.rows[ok], qy, qx)
        return out


def read_photo(rgb: np.ndarray, aligner: ProfileAligner, seg: Segmenter | None = None):
    """Find the profile in a photo and align it. Returns (curve_on_ref_rows, info)."""
    seg = seg or Segmenter()
    mask = seg.mask(rgb)
    h = mask.shape[0]
    best = None
    for side in ("left", "right"):
        pts = _edge_points(mask, side)
        if len(pts) < 30:
            continue
        for i in _candidates(pts, h):
            c, s, th = aligner.search(pts, pts[i])
            if best is None or c < best[0]:
                best = (c, side, i, s, th, pts)
    if best is None or not np.isfinite(best[0]):
        return None, {"found": False}
    c, side, i, s, th, pts = best
    curve = aligner.resample(pts, s, th, pts[i])
    _, q = aligner.cost(pts, s, th, pts[i])
    inwin = (q[:, 1] >= aligner.lo) & (q[:, 1] <= aligner.hi)
    info = {"found": True, "side": side, "cost": c / aligner.scale, "points": pts,
            "inwin": inwin, "nose": pts[i], "scale": s, "angle": th, "anchor": pts[i]}
    return curve, info


def draw(rgb: np.ndarray, info: dict) -> np.ndarray:
    """Photo with the matched outline (and nose tip) drawn on it."""
    out = rgb.copy()
    if not info.get("found"):
        return out
    pts = info["points"][info["inwin"]].copy()
    nose = np.array(info["nose"], float)
    if info["side"] == "right":
        pts[:, 0] = rgb.shape[1] - 1 - pts[:, 0]
        nose[0] = rgb.shape[1] - 1 - nose[0]
    t = max(2, rgb.shape[0] // 300)
    cv2.polylines(out, [pts.astype(np.int32).reshape(-1, 1, 2)], False, (63, 214, 208), t,
                  cv2.LINE_AA)
    cv2.circle(out, tuple(int(v) for v in nose), 3 * t, (242, 137, 43), -1, cv2.LINE_AA)
    return out


def px_scale() -> float:
    """Head radius in profile-render pixels (see head_curve framing)."""
    return PROFILE_SIZE * 0.5 / (1.25 * 1.15)


NOT_PROFILE_COST = 0.04     # above this the photo is probably not a side profile


class ProfileTerm:
    """The profile as extra equations for the per-part fit.

    The blended head's outline is approximated per face part: rows in the
    forehead segment follow the Crown weights, nose rows the Nose weights,
    lip rows Mouth and chin rows Jaw.
    """

    def __init__(self, curves: np.ndarray, head_ids, beard=False, weight=10.0):
        self.curves = curves.astype(float)
        self.sc = px_scale()
        mean = np.nanmean(self.curves, 0)
        self.mean = mean
        lm = curve_points(mean, self.sc)
        if lm is None:
            raise ValueError("profile reference not found")
        segs = segment_rows(lm, self.sc, len(mean))
        ok = np.isfinite(self.curves).all(0)
        self.segs = {k: v[ok[v]] for k, v in segs.items()}
        self.rows = np.concatenate([self.segs[k] for k in SEGMENTS])
        w = {"Crown": 0.6, "Nose": 1.0, "Mouth": 1.0, "Jaw": 1.0}
        if beard:
            w.update(Mouth=0.5, Jaw=0.2)
        self.w = {k: weight * v for k, v in w.items()}
        self.aligner = ProfileAligner(mean, self.sc, self.rows)
        self.photo = None
        self.pose = None

    def read(self, rgb, seg=None) -> dict:
        curve, info = read_photo(rgb, self.aligner, seg)
        if info.get("found"):
            self.photo = curve
            self.pose = (info["points"], info["anchor"], info["scale"], info["angle"])
        return info

    def predict(self, weights_by_part: dict, k_index: dict) -> np.ndarray:
        out = np.full(len(self.mean), np.nan)
        for part, rows in self.segs.items():
            w = np.zeros(len(self.curves))
            for h, x in weights_by_part.get(part, {}).items():
                if h in k_index:
                    w[k_index[h]] = x
            if w.sum() > 0:
                out[rows] = (w / w.sum()) @ self.curves[:, rows]
        return out

    def realign(self, pred: np.ndarray):
        """Re-fit scale/rotation of the photo outline against the current blend."""
        if self.pose is None:
            return
        pts, anchor, s, th = self.pose
        al = ProfileAligner(pred, self.sc, self.rows)
        c, s2, th2 = al.search(pts, anchor, s0=s, th0=th, fine=True)
        if np.isfinite(c):
            self.pose = (pts, anchor, s2, th2)
            self.photo = al.resample(pts, s2, th2, anchor)

    def equations(self, part: str, keep: np.ndarray):
        """(A rows x K', b) for one face part, or None. keep: head index subset."""
        if self.photo is None or part not in self.segs:
            return None
        rows = self.segs[part]
        rows = rows[np.isfinite(self.photo[rows])]
        if len(rows) < 3:
            return None
        sw = np.sqrt(self.w[part] / len(rows)) * np.sqrt(60)   # ~60 rows ~ weight 1
        a = self.curves[keep][:, rows].T / self.sc * sw
        b = self.photo[rows] / self.sc * sw
        return a, b

    def error(self, curve: np.ndarray) -> float:
        rows = self.rows[np.isfinite(self.photo[self.rows]) & np.isfinite(curve[self.rows])]
        if not len(rows):
            return np.nan
        return float(np.sqrt(np.mean((curve[rows] - self.photo[rows]) ** 2)) / self.sc)
