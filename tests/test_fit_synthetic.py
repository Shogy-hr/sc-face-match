"""End-to-end on synthetic heads: render -> landmarks -> fuse -> fit."""
import numpy as np
import pytest
from scfacematch import geometry as g
from scfacematch.fit import fit
from scfacematch.render import render, Part, Camera
from synth import head_pool, blend

lm_mod = pytest.importorskip("mediapipe")
from scfacematch.landmarks import Landmarker

PARTS = ["EyebrowLeft", "EyebrowRight", "EyeLeft", "EyeRight", "Nose", "EarLeft",
         "EarRight", "CheekLeft", "CheekRight", "Mouth", "Jaw", "Crown", "Neck"]


def landmarks_of(v, f, lm, yaws=(-18, 0, 18)):
    from scfacematch.landmarks import NoFaceFound
    views = []
    for y in yaws:
        try:
            views.append(lm.detect(render([Part(v, f)], Camera(), y)))
        except NoFaceFound:
            if abs(y) < 5:
                raise
    assert len(views) >= 2
    return g.fuse_views(views)


@pytest.fixture(scope="module")
def setup():
    lm = Landmarker()
    heads, f, masks = head_pool(k=14, seed=1, strength=0.5)
    lib = np.stack([landmarks_of(h, f, lm) for h in heads])
    return lm, heads, f, masks, lib


def test_pure_head_recovered(setup):
    lm, heads, f, masks, lib = setup
    for hid in (2, 9):
        t = landmarks_of(heads[hid], f, lm, yaws=(-15, 3, 17))  # different angles
        r = fit(t, lib, list(range(len(lib))), PARTS)
        assert r.best_single_head == hid
        top = {p: max(w, key=w.get) for p, w in r.parts.items()}
        hits = sum(top[p] == hid for p in g.REGIONS)
        assert hits >= len(g.REGIONS) - 3, top


def test_blend_beats_single_head(setup):
    lm, heads, f, masks, lib = setup
    truth = {p: {0: 1.0} for p in masks}
    truth["Nose"] = {5: 1.0}
    truth["Mouth"] = {7: 0.6, 3: 0.4}
    truth["Jaw"] = {11: 1.0}
    truth["EyeLeft"] = truth["EyeRight"] = {4: 1.0}
    v = blend(heads, masks, truth)
    t = landmarks_of(v, f, lm)
    r = fit(t, lib, list(range(len(lib))), PARTS)
    print({p: {k: round(x, 2) for k, x in w.items()} for p, w in r.parts.items()})
    print("err", r.error, "baseline", r.baseline_error, "improvement", r.improvement)
    assert r.error < r.baseline_error * 0.85
    for p, w in r.parts.items():
        assert len(w) <= 4 and abs(sum(w.values()) - 1) < 1e-6
