"""Fit Star Citizen DNA blends (<=4 heads per face part) to target landmarks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from . import geometry as g

MAX_HEADS = 4


@dataclass
class FitResult:
    # part -> {head_id: weight}
    parts: dict[str, dict[int, float]]
    error: float            # RMS landmark error after fit (normalised units)
    baseline_error: float   # RMS error of the single best head
    best_single_head: int
    aligned_target: np.ndarray
    predicted: np.ndarray
    eye_photo: tuple | None = None   # measured iris colour
    eye_game: tuple | None = None    # colour written to the character
    # 50 = as close as the average game head, 100 = landmarks match exactly
    part_scores: dict | None = None
    score: float | None = None
    refine_gain: float | None = None  # how much fine-tuning reduced the difference

    @property
    def improvement(self) -> float:
        """How much closer (%) the blend is than the single best head."""
        if self.baseline_error <= 0:
            return 0.0
        return float(100 * (1 - self.error / self.baseline_error))


def _simplex_ls(a: np.ndarray, b: np.ndarray, prior: np.ndarray | None,
                lam: float) -> np.ndarray:
    """min ||A w - b||^2 + lam ||w - prior||^2, w >= 0, sum w = 1, <=4 nonzero.

    A: (m, K). Solved as NNLS with a heavily weighted sum-to-one row, then
    pruned to the 4 largest weights and re-solved.
    """
    m, k = a.shape
    rho = 10.0 * (np.abs(a).max() + 1.0)
    rows, rhs = [a, rho * np.ones((1, k))], [b, [rho]]
    if prior is not None and lam > 0:
        rows.append(np.sqrt(lam) * np.eye(k))
        rhs.append(np.sqrt(lam) * prior)
    w, _ = nnls(np.vstack(rows), np.concatenate(rhs), maxiter=50 * k)
    if (w > 1e-6).sum() > MAX_HEADS:
        keep = np.argsort(-w)[:MAX_HEADS]
        sub = [r[:, keep] if r.shape[1] == k else r for r in rows]
        if prior is not None and lam > 0:
            sub[-1] = np.sqrt(lam) * np.eye(k)[:, keep]
        ws, _ = nnls(np.vstack(sub), np.concatenate(rhs), maxiter=50 * k)
        w = np.zeros(k)
        w[keep] = ws
    w[w < 1e-4] = 0
    return w / w.sum() if w.sum() > 0 else np.eye(k)[0]


def fit(target: np.ndarray, heads: np.ndarray, head_ids: list[int],
        part_names: list[str], regularization: float = 0.05,
        swap_lr: bool = False, symmetric: bool = False,
        iterations: int = 6) -> FitResult:
    """target: (468,3) fused landmarks. heads: (K,468,3) library landmarks."""
    heads = np.stack([g.normalize(h) for h in heads])
    k = len(heads)
    regs = g.regions(swap_lr)
    target = g.normalize(target)

    # Single best head (baseline) and whole-face blend.
    errs = []
    for h in heads:
        al = g.apply(g.umeyama(target, h), target)
        errs.append(np.sqrt(((al - h) ** 2).sum(1).mean()))
    best = int(np.argmin(errs))
    baseline = float(errs[best])

    weights = {p: np.eye(k)[best] for p in part_names}
    aligned = g.apply(g.umeyama(target, heads[best]), target)

    for _ in range(iterations):
        # whole-face blend acts as prior for each part and drives Neck
        a_all = heads.reshape(k, -1).T
        w_global = _simplex_ls(a_all, aligned.reshape(-1), None, 0)
        for p in part_names:
            idx = regs.get(p)
            if not idx:
                weights[p] = w_global
                continue
            a = heads[:, idx, :].reshape(k, -1).T
            # scale the prior by how much heads differ in this region
            spread = ((a - a.mean(1, keepdims=True)) ** 2).sum() / k
            lam = regularization * spread
            weights[p] = _simplex_ls(a, aligned[idx].reshape(-1), w_global, lam)
        if symmetric:
            for l, r in g.MIRROR_PAIRS:
                if l in weights and r in weights:
                    avg = (weights[l] + weights[r]) / 2
                    keep = np.argsort(-avg)[:MAX_HEADS]
                    w = np.zeros(k)
                    w[keep] = avg[keep]
                    weights[l] = weights[r] = w / w.sum()
        pred = _predict(heads, weights, regs, w_global)
        aligned = g.apply(g.umeyama(target, pred), target)

    pred = _predict(heads, weights, regs, w_global)
    err = float(np.sqrt(((aligned - pred) ** 2).sum(1).mean()))
    parts = {p: {head_ids[i]: float(w[i]) for i in np.nonzero(w)[0]}
             for p, w in weights.items()}
    return FitResult(parts, err, baseline, head_ids[best], aligned, pred)


def _predict(heads, weights, regs, w_global):
    """Approximate the blended landmark set for given per-part weights."""
    k, n, d = heads.shape
    acc = np.zeros((n, d))
    cnt = np.zeros(n)
    for p, w in weights.items():
        idx = regs.get(p)
        if not idx:
            continue
        acc[idx] += np.tensordot(w, heads[:, idx, :], axes=1)
        cnt[idx] += 1
    base = np.tensordot(w_global, heads, axes=1)
    miss = cnt == 0
    acc[miss] = base[miss]
    cnt[miss] = 1
    return acc / cnt[:, None]
