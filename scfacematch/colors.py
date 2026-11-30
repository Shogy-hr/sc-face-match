"""Colours measured on the photos (currently: eye colour)."""
from __future__ import annotations

import colorsys

import numpy as np


def iris_color(rgb: np.ndarray, iris: np.ndarray) -> tuple[int, int, int] | None:
    """Median iris colour from MediaPipe's 10 iris points (centre + 4 per eye).

    Samples a ring between the pupil and the limbus, skipping specular
    highlights, eyelid shadow and pupil.
    """
    if iris is None or len(iris) < 10:
        return None
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    samples = []
    for c, ring in ((iris[0], iris[1:5]), (iris[5], iris[6:10])):
        r = float(np.mean(np.linalg.norm(ring - c, axis=1)))
        if r < 2:
            continue
        x0, x1 = int(max(0, c[0] - r)), int(min(w, c[0] + r + 1))
        y0, y1 = int(max(0, c[1] - r)), int(min(h, c[1] + r + 1))
        d = np.hypot(xx[y0:y1, x0:x1] - c[0], yy[y0:y1, x0:x1] - c[1])
        px = rgb[y0:y1, x0:x1][(d > 0.35 * r) & (d < 0.85 * r)].astype(float)
        if len(px) == 0:
            continue
        lum = px.mean(1)
        keep = (lum > np.percentile(lum, 15)) & (lum < np.percentile(lum, 85))
        samples.append(px[keep] if keep.any() else px)
    if not samples:
        return None
    med = np.median(np.concatenate(samples), axis=0)
    return tuple(int(v) for v in med)


def to_game_eye_color(photo_rgb) -> tuple[int, int, int]:
    """Photo iris colour -> EyeColor tint.

    Irises photograph dark (lids shade them), while the game multiplies its
    iris texture by this colour; keep hue, lift brightness into a sane range.
    """
    r, g, b = (v / 255 for v in photo_rgb)
    hh, ss, vv = colorsys.rgb_to_hsv(r, g, b)
    vv = float(np.clip(vv * 2.2, 0.25, 0.72))
    ss = float(np.clip(ss * 1.15, 0.05, 0.75))
    out = colorsys.hsv_to_rgb(hh, ss, vv)
    return tuple(int(round(v * 255)) for v in out)


def hex_of(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb[:3])
