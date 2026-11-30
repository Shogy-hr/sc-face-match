"""Linear calibration from detected landmarks to true head geometry.

A face landmarker has a strong "average face" prior: on a face whose nose is
10 mm wider than average it reports maybe 4 mm. The head library gives us,
for ~60 heads, both what the landmarker *sees* on a render and where those
points *really* are on the mesh. From that we learn, per face region and
axis, the best linear predictor  true = mean_true + beta * (seen - mean_seen),
and apply it to the photo landmarks before fitting.
"""
from __future__ import annotations

import numpy as np

from . import geometry as g


def _procrustes_mean(xs, iters=3):
    m = g.normalize(xs[0])
    for _ in range(iters):
        al = np.stack([g.apply(g.umeyama(x, m), x) for x in xs])
        m = g.normalize(al.mean(0))
    return m, np.stack([g.apply(g.umeyama(x, m), x) for x in xs])


def calibrate(det: np.ndarray, geo: np.ndarray) -> dict:
    gm, ga = _procrustes_mean([g.normalize(x) for x in geo])
    da = np.stack([g.apply(g.umeyama(g.normalize(x), gm), g.normalize(x)) for x in det])
    dm = da.mean(0)
    beta = np.ones((len(gm), 3))
    corr = {}
    groups = dict(g.REGIONS)
    covered = sorted({i for v in groups.values() for i in v})
    groups["_rest"] = [i for i in range(len(gm)) if i not in set(covered)]
    for name, idx in groups.items():
        if not idx:
            continue
        cs = []
        for a in range(3):
            x = (da[:, idx, a] - dm[idx, a]).ravel()
            y = (ga[:, idx, a] - gm[idx, a]).ravel()
            xx = x @ x
            b = (x @ y) / xx if xx > 1e-12 else 0.0
            beta[idx, a] = np.clip(b, 0.0, 3.0)
            c = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else 0.0
            cs.append(float(c))
        corr[name] = cs
    return {"geo_mean": gm, "det_mean": dm, "beta": beta, "corr": corr}


def apply(cal: dict, target: np.ndarray) -> np.ndarray:
    t = g.normalize(target)
    t = g.apply(g.umeyama(t, cal["det_mean"]), t)
    return cal["geo_mean"] + cal["beta"] * (t - cal["det_mean"])


def quality(cal: dict) -> float:
    """Mean correlation between seen and true landmark offsets (0..1)."""
    vals = [c for k, v in cal["corr"].items() if k != "_rest" for c in v]
    return float(np.mean(vals)) if vals else 0.0
