"""Landmark regions, alignment and multi-view fusion."""
from __future__ import annotations

import numpy as np

# MediaPipe Face Mesh indices. "Left" = the person's own left side
# (appears on the right of a non-mirrored photo).
_L_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
_R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
_L_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
_R_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0,
         267, 269, 270, 409, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
         191, 80, 81, 82, 13, 312, 311, 310, 415, 164, 167, 393, 92, 322]
_NOSE = [1, 2, 4, 5, 6, 19, 94, 97, 98, 326, 327, 168, 195, 197, 64, 294, 48,
         278, 115, 344, 220, 440, 45, 275, 129, 358, 102, 331, 49, 279, 3, 248,
         51, 281, 236, 456, 131, 360, 134, 363, 141, 370, 125, 354, 218, 438]
_L_CHEEK = [425, 411, 427, 436, 280, 352, 346, 347, 330, 266, 371, 423, 426,
            376, 433, 416, 434, 432, 422, 430, 431, 262, 369, 395, 394, 364]
_R_CHEEK = [205, 187, 207, 216, 50, 123, 117, 118, 101, 36, 142, 203, 206,
            147, 213, 192, 214, 212, 202, 210, 211, 32, 140, 170, 169, 135]
_JAW = [152, 148, 176, 149, 150, 136, 172, 58, 132, 377, 400, 378, 379, 365,
        397, 288, 361, 199, 175, 171, 396, 200, 428, 208, 32, 262, 18, 83, 313,
        201, 421, 194, 418]
_CROWN = [10, 338, 297, 332, 284, 109, 67, 103, 54, 21, 251, 151, 9, 108, 69,
          104, 68, 337, 299, 333, 298, 71, 301, 8]
_L_EAR = [356, 389, 454, 323, 447, 366, 264, 368, 383, 372, 345]
_R_EAR = [127, 162, 234, 93, 227, 137, 34, 139, 156, 143, 116]

REGIONS: dict[str, list[int]] = {
    "EyebrowLeft": _L_BROW, "EyebrowRight": _R_BROW,
    "EyeLeft": _L_EYE, "EyeRight": _R_EYE,
    "Nose": _NOSE,
    "EarLeft": _L_EAR, "EarRight": _R_EAR,
    "CheekLeft": _L_CHEEK, "CheekRight": _R_CHEEK,
    "Mouth": _LIPS, "Jaw": _JAW, "Crown": _CROWN,
    # Neck has no facial landmarks: it uses the whole-face fit.
}

MIRROR_PAIRS = [("EyebrowLeft", "EyebrowRight"), ("EyeLeft", "EyeRight"),
                ("EarLeft", "EarRight"), ("CheekLeft", "CheekRight")]

# Rigid, expression-independent points used for pose alignment.
# (No chin points: a beard or an open mouth moves the visible chin, which
# would change the face's measured size and skew every other proportion.)
STABLE = [6, 168, 197, 195, 5, 4, 1, 33, 133, 263, 362, 10, 151, 9, 234, 454,
          127, 356, 98, 327]


def regions(swap_lr: bool = False) -> dict[str, list[int]]:
    if not swap_lr:
        return REGIONS
    out = dict(REGIONS)
    for a, b in MIRROR_PAIRS:
        out[a], out[b] = REGIONS[b], REGIONS[a]
    return out


def umeyama(src: np.ndarray, dst: np.ndarray, w: np.ndarray | None = None,
            scale: bool = True):
    """Similarity (s, R, t) minimising sum w*||s R src + t - dst||^2."""
    if w is None:
        w = np.ones(len(src))
    w = w / w.sum()
    mu_s = (w[:, None] * src).sum(0)
    mu_d = (w[:, None] * dst).sum(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = (w[:, None] * xd).T @ xs
    u, d, vt = np.linalg.svd(cov)
    dim = src.shape[1]
    s_fix = np.eye(dim)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_fix[-1, -1] = -1
    r = u @ s_fix @ vt
    var_s = (w * (xs ** 2).sum(1)).sum()
    s = (d * np.diag(s_fix)).sum() / var_s if scale else 1.0
    t = mu_d - s * r @ mu_s
    return s, r, t


def apply(sim, x):
    s, r, t = sim
    return s * x @ r.T + t


def normalize(x: np.ndarray) -> np.ndarray:
    """Centre on stable points and scale to unit RMS radius."""
    c = x[STABLE].mean(0)
    y = x - c
    return y / np.sqrt((y[STABLE] ** 2).sum(1).mean())


def yaw_of(x: np.ndarray, ref: np.ndarray) -> float:
    """Approximate yaw (degrees) of landmark set x relative to ref."""
    _, r, _ = umeyama(ref[STABLE], x[STABLE])
    return float(np.degrees(np.arctan2(r[0, 2], r[2, 2])))


def fuse_views(views: list[np.ndarray], ref_index: int | None = None) -> np.ndarray:
    """Fuse landmark sets from several head angles into one frontal set.

    Each view is rigidly aligned to the most frontal view; every landmark is
    weighted by how directly it faced the camera in that view, so the hidden
    side of a turned head contributes little.
    """
    views = [normalize(v) for v in views]
    if len(views) == 1:
        return views[0]
    if ref_index is None:
        # Most frontal = most left/right symmetric.
        ref_index = int(np.argmin([_asymmetry(v) for v in views]))
    ref = views[ref_index]
    centroid = ref.mean(0)
    normals = ref - centroid
    normals[:, 1] *= 0.3  # face normals point mostly forward/sideways
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    acc = np.zeros_like(ref)
    wsum = np.zeros(len(ref))
    for v in views:
        sim = umeyama(v[STABLE], ref[STABLE])
        aligned = apply(sim, v)
        r = sim[1]
        n_view = normals @ r  # ref->view rotation is r.T, applied to rows
        vis = np.clip(-n_view[:, 2], 0.05, 1.0) ** 2  # camera looks along +z
        acc += vis[:, None] * aligned
        wsum += vis
    return normalize(acc / wsum[:, None])


def _asymmetry(v: np.ndarray) -> float:
    pairs = [(33, 263), (133, 362), (234, 454), (61, 291), (98, 327)]
    nose = v[1]
    return float(sum(abs(np.linalg.norm(v[a] - nose) - np.linalg.norm(v[b] - nose))
                     for a, b in pairs))


def landmark_weights(beard: bool = False) -> np.ndarray:
    """How much to trust each landmark when fitting.

    A beard hides the jawline and chin, so the landmarker partly guesses
    them: trust those (and the cheeks/mouth a bit) less and let the rest of
    the face decide.
    """
    w = np.ones(468)
    if beard:
        # the beard outline sits outside the real jaw and lower cheeks: it makes
        # a face look wider and heavier than the skull underneath
        w[REGIONS["CheekLeft"]] = 0.4
        w[REGIONS["CheekRight"]] = 0.4
        w[REGIONS["Mouth"]] = 0.7
        w[REGIONS["Jaw"]] = 0.08
    return w
