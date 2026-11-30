"""Per-angle 2D matching ("analysis by angle").

Each photo is compared with every library head rendered from the same angle,
using only image-plane (x, y) landmarks - the part a face landmarker measures
reliably. No 3D fusion and no depth estimate are involved, so a 60° profile
is compared with heads at 60°, not squeezed into a frontal view.
"""
from __future__ import annotations

import numpy as np

from . import geometry as g
from .fit import FitResult, _predict, _simplex_ls

STABLE = g.STABLE
# Photos estimated at or beyond this angle are near-profiles: the landmarker
# invents the hidden half of the face there, so they are left out of the fit.
MAX_USABLE_YAW = 56.0


def norm2d(x: np.ndarray) -> np.ndarray:
    """Centre on stable points and scale to unit RMS radius (2D)."""
    c = x[STABLE].mean(0)
    y = x - c
    return y / np.sqrt((y[STABLE] ** 2).sum(1).mean())


def _align(src, dst, w=None):
    return g.apply(g.umeyama(src, dst, w), src)


def _rms(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(1).mean()))


class AngleBank:
    """Library head landmarks at any yaw, interpolated between grid angles."""

    def __init__(self, views: np.ndarray, yaws: np.ndarray):
        k, y = views.shape[:2]
        self.yaws = np.asarray(yaws, float)
        self.v = np.full(views.shape, np.nan)
        for i in range(k):
            for j in range(y):
                if np.isfinite(views[i, j]).all():
                    self.v[i, j] = norm2d(views[i, j].astype(float))
        # mean head per angle (aligned) - used to estimate photo angles
        self.templates = []
        for j in range(y):
            ok = [self.v[i, j] for i in range(k) if np.isfinite(self.v[i, j]).all()]
            if not ok:
                self.templates.append(None)
                continue
            m = ok[0]
            for _ in range(2):
                m = norm2d(np.mean([_align(x, m) for x in ok], axis=0))
            self.templates.append(m)

    def estimate_yaw(self, photo: np.ndarray) -> float:
        """Angle of a photo, found by which grid angle it matches best."""
        p = norm2d(photo)
        errs = np.array([_rms(_align(p, t), t) if t is not None else np.inf
                         for t in self.templates])
        j = int(np.argmin(errs))
        # parabolic refinement between neighbours
        if 0 < j < len(errs) - 1 and np.isfinite(errs[j - 1:j + 2]).all():
            a, b, c = errs[j - 1:j + 2]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den > 1e-12 else 0.0
            step = self.yaws[j + 1] - self.yaws[j]
            return float(self.yaws[j] + np.clip(off, -0.5, 0.5) * step)
        return float(self.yaws[j])

    def at(self, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        """(K, 468, 2) heads at this yaw and a (K,) mask of usable heads."""
        ys = self.yaws
        yaw = float(np.clip(yaw, ys[0], ys[-1]))
        jb = int(np.searchsorted(ys, yaw))
        jb = min(max(jb, 1), len(ys) - 1)
        ja = jb - 1
        t = (yaw - ys[ja]) / (ys[jb] - ys[ja])
        a, b = self.v[:, ja], self.v[:, jb]
        out = (1 - t) * a + t * b
        okb = np.isfinite(b).all(axis=(1, 2))
        oka = np.isfinite(a).all(axis=(1, 2))
        out[~okb] = a[~okb]          # only one neighbour rendered: use it
        out[~oka] = b[~oka]
        mask = oka | okb
        for i in np.nonzero(mask)[0]:
            out[i] = norm2d(out[i])
        return out, mask


def fit_views(photos: list[np.ndarray], bank: AngleBank, head_ids: list[int],
              part_names: list[str], regularization: float = 0.05,
              swap_lr: bool = False, symmetric: bool = False, iterations: int = 6,
              beard: bool = False, profile=None):
    """photos: list of (468, 2) image landmarks. Returns (FitResult, yaws)."""
    yaws = [bank.estimate_yaw(p) for p in photos]
    heads, masks = zip(*(bank.at(y) for y in yaws))
    mask = np.logical_and.reduce(masks)
    keep = np.nonzero(mask)[0]
    heads = [h[keep] for h in heads]
    all_ids = list(head_ids)
    ids = [head_ids[i] for i in keep]
    k = len(ids)
    targets = [norm2d(p) for p in photos]
    regs = g.regions(swap_lr)
    lw = g.landmark_weights(beard)
    sq = np.sqrt(lw)

    def rows(idx, d=2):
        return np.repeat(sq[idx], d)

    # single best head over all photos
    errs = [np.mean([_rms(_align(t, h[i]), h[i]) for t, h in zip(targets, heads)])
            for i in range(k)]
    best = int(np.argmin(errs))
    baseline = float(errs[best])
    weights = {p: np.eye(k)[best] for p in part_names}
    w_global = np.eye(k)[best]

    def preds():
        return [_predict(h, weights, regs, w_global) for h in heads]

    aligned = [_align(t, h[best], lw) for t, h in zip(targets, heads)]
    all_idx = np.arange(468)
    use_prof = profile is not None and profile.photo is not None
    prof_err_mean = profile.error(profile.mean) if use_prof else None

    def with_profile(a, b, parts_):
        if not use_prof:
            return a, b
        for q in parts_:
            eq = profile.equations(q, keep)
            if eq is not None:
                a = np.vstack([a, eq[0]])
                b = np.concatenate([b, eq[1]])
        return a, b

    for _ in range(iterations):
        a_all = np.vstack([h.reshape(k, -1).T * rows(all_idx)[:, None] for h in heads])
        b_all = np.concatenate([a.reshape(-1) * rows(all_idx) for a in aligned])
        a_all, b_all = with_profile(a_all, b_all, ("Crown", "Nose", "Mouth", "Jaw"))
        w_global = _simplex_ls(a_all, b_all, None, 0)
        for p in part_names:
            idx = regs.get(p)
            if not idx:
                weights[p] = w_global
                continue
            raw = np.vstack([h[:, idx, :].reshape(k, -1).T for h in heads])
            a = raw * np.tile(rows(idx), len(heads))[:, None]
            b = np.concatenate([al[idx].reshape(-1) * rows(idx) for al in aligned])
            a, b = with_profile(a, b, (p,))
            # The pull towards the whole-face blend is sized from the UNweighted
            # data, so a low-trust region (jaw under a beard) really does lean
            # on the rest of the face instead of keeping its own answer.
            spread = ((raw - raw.mean(1, keepdims=True)) ** 2).sum() / k
            weights[p] = _simplex_ls(a, b, w_global, regularization * spread + 1e-12)
        if symmetric:
            for l, r in g.MIRROR_PAIRS:
                if l in weights and r in weights:
                    avg = (weights[l] + weights[r]) / 2
                    top = np.argsort(-avg)[:4]
                    w = np.zeros(k)
                    w[top] = avg[top]
                    weights[l] = weights[r] = w / w.sum()
        aligned = [_align(t, pr, lw) for t, pr in zip(targets, preds())]
        if use_prof:
            profile.realign(profile.predict(_by_id(weights, ids), {h: i for i, h in enumerate(all_ids)}))

    pr = preds()
    err = float(np.mean([_rms(a, p) for a, p in zip(aligned, pr)]))
    parts = {p: {ids[i]: float(w[i]) for i in np.nonzero(w)[0]} for p, w in weights.items()}
    res = FitResult(parts, err, baseline, ids[best], aligned[0], pr[0])
    res.part_scores, res.score = _scores(targets, heads, aligned, pr, regs, lw)
    if use_prof and prof_err_mean:
        e = profile.error(profile.predict(parts, {h: i for i, h in enumerate(all_ids)}))
        res.part_scores["Profile"] = float(np.clip(50 + 50 * (1 - e / prof_err_mean), 0, 100))
    return res, yaws


def _by_id(weights, ids):
    return {p: {ids[i]: float(w[i]) for i in np.nonzero(w)[0]} for p, w in weights.items()}


def _scores(targets, heads, aligned, preds, regs, lw):
    """Per-region likeness compared with the average game head.

    score = 50 + 50 * (1 - fit_error / average_head_error), clipped to 0..100:
    50 means "no closer than an average head", 100 "landmarks match exactly".
    """
    means = [norm2d(h.mean(0)) for h in heads]
    mean_al = [_align(t, m, lw) for t, m in zip(targets, means)]
    out = {}
    for part, idx in regs.items():
        e_fit = np.mean([_rms(a[idx], p[idx]) for a, p in zip(aligned, preds)])
        e_avg = np.mean([_rms(a[idx], m[idx]) for a, m in zip(mean_al, means)])
        out[part] = float(np.clip(50 + 50 * (1 - e_fit / max(e_avg, 1e-9)), 0, 100))
    w = {p: float(np.mean(lw[idx])) * len(idx) for p, idx in regs.items()}
    total = sum(out[p] * w[p] for p in out) / sum(w.values())
    return out, float(total)
