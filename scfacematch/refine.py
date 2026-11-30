"""Fine-tuning by analysis-by-synthesis.

Starting from the per-angle fit, try small changes to the head weights of
each face part, build each candidate with the learned blend model, render it
at the angles of the user's photos, run the same landmarker and keep only
changes that bring the landmarks closer to the photos.
"""
from __future__ import annotations

import time

import numpy as np

from . import geometry as g
from .heads import frame_of
from .landmarks import Landmarker, NoFaceFound
from .render import Camera, render
from .views import _align, _rms, norm2d

MAX_HEADS = 4


class Evaluator:
    def __init__(self, model, lib, photos2d, yaws, lm: Landmarker, beard=False, size=560,
                 profile=None, profile_weight=2.0):
        self.m, self.lm, self.size = model, lm, size
        # side outline of each candidate vs the profile photo (same framing as library)
        pf = lib.meta.get("profile_frame")
        self.profile = profile if (profile is not None and profile.photo is not None and pf) else None
        if self.profile is not None:
            self.pframe = (np.array(pf[:3]), pf[3])
            self.pose0 = self.profile.pose
        self.pw = profile_weight
        self.cam = Camera(np.array(lib.meta["up"], float), np.array(lib.meta["forward"], float),
                          tuple(lib.meta.get("frame", (0, 0, 1))))
        self.targets = [norm2d(p) for p in photos2d]
        self.yaws = list(yaws)
        self.lw = g.landmark_weights(beard)
        self.regs = g.REGIONS
        self.count = 0

    def landmarks(self, weights):
        v = self.m.predict(weights)
        parts = self.m.parts(v)
        c, r = frame_of(self.m.head_vertices(v), self.cam)
        out = []
        for y in self.yaws:
            img = render(parts, self.cam, y, size=self.size, center=c, radius=r)
            try:
                out.append(norm2d(self.lm.detect(img)[:, :2]))
            except NoFaceFound:
                out.append(None)
        self.count += 1
        return out

    def profile_error(self, weights) -> float:
        from .profile import head_curve
        v = self.m.predict(weights)
        curve = head_curve(self.m.parts(v), self.cam, *self.pframe)
        self.profile.pose = self.pose0
        self.profile.realign(curve)
        return self.profile.error(curve)

    def error(self, weights, per_region=False):
        lms = self.landmarks(weights)
        if any(x is None for x in lms):
            return (np.inf, {}) if per_region else np.inf
        al = [_align(t, x, self.lw) for t, x in zip(self.targets, lms)]
        w = self.lw[:, None]
        tot = float(np.mean([np.sqrt((w * (a - x) ** 2).sum() / self.lw.sum())
                             for a, x in zip(al, lms)]))
        if self.profile is not None:
            pe = self.profile_error(weights)
            if np.isfinite(pe):
                tot += self.pw * pe
        if not per_region:
            return tot
        reg = {p: float(np.mean([_rms(a[idx], x[idx]) for a, x in zip(al, lms)]))
               for p, idx in self.regs.items()}
        return tot, reg


def _mix(cur: dict, head: int, alpha: float) -> dict:
    w = {h: x * (1 - alpha) for h, x in cur.items()}
    w[head] = w.get(head, 0) + alpha
    if len(w) > MAX_HEADS:
        for h in sorted(w, key=w.get)[:len(w) - MAX_HEADS]:
            del w[h]
    s = sum(w.values())
    return {h: x / s for h, x in w.items() if x / s > 0.02}


def refine(ev: Evaluator, weights: dict, candidates: dict, max_evals=600, symmetric=False,
           progress=None, log=print):
    """Greedy search, coarse to fine.

    For each face part try moving its weights towards every candidate head and
    keep the best improvement; repeat a step size until nothing improves, then
    use a smaller step (35% -> 15% -> 6%). Measured on real heads and photos:
    140 tries gave 71.7 -> 600 tries 73-75, beyond that gains flatten out.
    """
    pairs = {a: b for a, b in g.MIRROR_PAIRS}
    pairs.update({b: a for a, b in g.MIRROR_PAIRS})
    best = {p: dict(w) for p, w in weights.items()}
    best_err = start = ev.error(best)
    t0 = time.time()
    parts = [p for p in best if p in g.REGIONS]
    for alpha in (0.35, 0.15, 0.06):
        while ev.count < max_evals:
            improved = False
            for p in parts:
                if symmetric and p in pairs and parts.index(pairs[p]) < parts.index(p):
                    continue
                trial_best = None
                heads = list(dict.fromkeys(candidates.get(p, []) + list(best[p])))
                for h in heads:
                    if best[p].get(h, 0) >= 0.95 or ev.count >= max_evals:
                        continue
                    trial = {q: dict(w) for q, w in best.items()}
                    trial[p] = _mix(best[p], h, alpha)
                    if symmetric and p in pairs and pairs[p] in trial:
                        trial[pairs[p]] = dict(trial[p])
                    e = ev.error(trial)
                    if e < best_err - 1e-6 and (trial_best is None or e < trial_best[0]):
                        trial_best = (e, trial)
                    if progress:
                        progress(ev.count, max_evals, best_err / start)
                if trial_best:
                    best_err, best = trial_best
                    improved = True
            if not improved:
                break
        if ev.count >= max_evals:
            break
    if getattr(ev, "profile", None) is not None:
        ev.profile.pose = ev.pose0
    log(f"Fino podešavanje: {ev.count} pokušaja, razlika smanjena za "
        f"{100 * (1 - best_err / start):.0f}% ({time.time() - t0:.0f} s)")
    return best, start, best_err


def candidates_for(lib, photos2d, yaws, weights, n_global=10, n_region=8):
    """Heads worth trying per part: best overall and best for that region."""
    from .views import AngleBank
    bank = AngleBank(lib.views, lib.view_yaws)
    heads = [bank.at(y)[0] for y in yaws]
    targets = [norm2d(p) for p in photos2d]
    k = len(lib.head_ids)
    whole = np.zeros(k)
    region = {p: np.zeros(k) for p in g.REGIONS}
    for t, h in zip(targets, heads):
        for i in range(k):
            if not np.isfinite(h[i]).all():
                whole[i] += np.inf
                continue
            al = _align(t, h[i])
            whole[i] += _rms(al, h[i])
            for p, idx in g.REGIONS.items():
                region[p][i] += _rms(al[idx], h[i][idx])
    top = [lib.head_ids[i] for i in np.argsort(whole)[:n_global]]
    out = {}
    for p in weights:
        if p not in g.REGIONS:
            continue
        mine = [lib.head_ids[i] for i in np.argsort(region[p])[:n_region]]
        c = list(dict.fromkeys(mine + top))
        out[p] = [h for h in c if weights[p].get(h, 0) < 0.9]
    return out
