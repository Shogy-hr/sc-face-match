"""Library build (orientation, landmark->mesh correspondence, calibration) and
matching on synthetic heads with known DNA."""
import numpy as np
import pytest
from scfacematch import calib, geometry as g
from scfacematch.fit import fit
from scfacematch.heads import process_heads, find_dna_meshes, head_parts, landmarks_for
from synth import head_pool, blend, glb_like

pytest.importorskip("mediapipe")
from scfacematch.landmarks import Landmarker

PARTS = list(g.REGIONS) + ["Neck"]


@pytest.fixture(scope="module")
def lib():
    lm = Landmarker()
    heads, f, masks = head_pool(k=16, seed=3, strength=0.5)
    glbs = {i: glb_like(h, f) for i, h in enumerate(heads)}
    dna = find_dna_meshes(glbs[0], glbs[1])
    assert "node0|head_skin" in dna
    ids, det, geo, thumbs, cal, cam = process_heads(glbs.items(), dna, "", lm, log=lambda *_: None)
    return dict(lm=lm, heads=heads, f=f, masks=masks, ids=ids, det=det, geo=geo, cal=cal,
                cam=cam, dna=dna)


def test_orientation_and_geo(lib):
    assert lib["cam"].forward.tolist() == [0, 0, 1]
    assert len(lib["ids"]) >= 14
    # geo landmarks really differ between heads, det ones are shrunk
    print("calibration corr", {k: [round(c, 2) for c in v] for k, v in lib["cal"]["corr"].items()})
    assert calib.quality(lib["cal"]) > 0.2


def _target(lib, truth, yaws=(-27, 2, 31)):
    v = blend(lib["heads"], lib["masks"], truth)
    meshes = glb_like(v, lib["f"])
    parts, dv = head_parts(meshes, lib["dna"], "")
    from scfacematch.render import render
    from scfacematch.heads import frame_of
    c, r = frame_of(dv, lib["cam"])
    views = []
    for y in yaws:
        try:
            views.append(lib["lm"].detect(render(parts, lib["cam"], y, center=c, radius=r)))
        except Exception:
            pass
    return g.fuse_views(views)


def test_pure_head_recovered_from_new_angles(lib):
    ok = 0
    for hid in (2, 7, 12):
        t = _target(lib, {p: {hid: 1.0} for p in lib["masks"]})
        r = fit(t, lib["det"], lib["ids"], PARTS)
        top = {p: max(w, key=w.get) for p, w in r.parts.items()}
        ok += sum(v == hid for v in top.values())
        assert r.best_single_head == hid
    assert ok >= 0.9 * 3 * len(PARTS)


def test_blend(lib):
    truth = {p: {0: 1.0} for p in lib["masks"]}
    truth["Nose"] = {5: 1.0}
    truth["Jaw"] = {11: 1.0}
    truth["EyeLeft"] = truth["EyeRight"] = {4: 1.0}
    t = _target(lib, truth)
    for mode in ("geo", "det"):
        tgt = calib.apply(lib["cal"], t) if mode == "geo" else t
        heads = lib["geo"] if mode == "geo" else lib["det"]
        r = fit(tgt, heads, lib["ids"], PARTS)
        print(mode, "impr %.0f%%" % r.improvement,
              {p: {k: round(x, 2) for k, x in r.parts[p].items()} for p in ("Nose", "Jaw", "EyeLeft", "Crown")})
    r = fit(t, lib["det"], lib["ids"], PARTS)
    assert r.improvement > 15
    for w in r.parts.values():
        assert len(w) <= 4 and abs(sum(w.values()) - 1) < 1e-6
