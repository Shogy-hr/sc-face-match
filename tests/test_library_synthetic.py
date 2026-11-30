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


def test_views_mode_off_grid_angles(lib):
    """Per-angle 2D matching: photos at angles between the grid steps."""
    from scfacematch.heads import landmarks_for, head_parts, YAW_GRID
    from scfacematch.views import AngleBank, fit_views
    from scfacematch.render import render
    from scfacematch.heads import frame_of
    grids = []
    for i in lib["ids"]:
        parts, dv = head_parts(glb_like(lib["heads"][i], lib["f"]), lib["dna"], "")
        grids.append(landmarks_for(parts, dv, lib["cam"], lib["lm"], grid=(-30.0, -15.0, 0.0, 15.0, 30.0))[2])
    bank = AngleBank(np.stack(grids), np.array([-30.0, -15.0, 0.0, 15.0, 30.0]))
    for hid in (4, 10):
        parts, dv = head_parts(glb_like(lib["heads"][hid], lib["f"]), lib["dna"], "")
        c, r = frame_of(dv, lib["cam"])
        photos = [lib["lm"].detect(render(parts, lib["cam"], y, center=c, radius=r * 1.2))[:, :2]
                  for y in (-22, 3, 19)]
        res, yaws = fit_views(photos, bank, lib["ids"], PARTS)
        assert res.best_single_head == hid
        assert abs(yaws[0] + 22) <= 10 and abs(yaws[1] - 3) <= 10 and abs(yaws[2] - 19) <= 10, yaws
        tops = [max(w, key=w.get) for w in res.parts.values()]
        # Synthetic masks (no back of head, no ears) are a poor stand-in for SC
        # heads and the newer MediaPipe model tracks them loosely; real-head
        # accuracy is measured on the user's machine with `selftest`.
        assert sum(t == hid for t in tops) >= 3


def test_beard_changes_jaw_not_eyes(lib):
    """'Has a beard' must actually change the jaw solution (it used to cancel out)."""
    from scfacematch.heads import landmarks_for, head_parts, frame_of
    from scfacematch.views import AngleBank, fit_views
    from scfacematch.render import render
    grid = (-30.0, -15.0, 0.0, 15.0, 30.0)
    views = []
    for i in lib["ids"]:
        parts, dv = head_parts(glb_like(lib["heads"][i], lib["f"]), lib["dna"], "")
        views.append(landmarks_for(parts, dv, lib["cam"], lib["lm"], grid=grid)[2])
    bank = AngleBank(np.stack(views), np.array(grid))
    truth = {p: {2: 1.0} for p in lib["masks"]}
    truth["Jaw"] = {9: 1.0}
    v = blend(lib["heads"], lib["masks"], truth)
    parts, dv = head_parts(glb_like(v, lib["f"]), lib["dna"], "")
    c, r = frame_of(dv, lib["cam"])
    photos = [lib["lm"].detect(render(parts, lib["cam"], y, center=c, radius=r * 1.2))[:, :2]
              for y in (-20, 0, 20)]
    no, _ = fit_views(photos, bank, lib["ids"], PARTS, regularization=0.3)
    yes, _ = fit_views(photos, bank, lib["ids"], PARTS, regularization=0.3, beard=True)
    diff = lambda p: sum(abs(no.parts[p].get(h, 0) - yes.parts[p].get(h, 0)) for h in lib["ids"])
    assert diff("Jaw") > 0.05
    assert diff("Jaw") > diff("EyeLeft")
