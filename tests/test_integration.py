"""Full flow with StarBreaker mocked: template .chf -> library -> photos -> .chf."""
import numpy as np
import pytest
import trimesh
from PIL import Image

pytest.importorskip("mediapipe")

from scfacematch import heads as H, pipeline, starbreaker
from scfacematch.chf import ChfFile
from scfacematch.render import render, Camera, Part
from synth import head_pool, blend, glb_like, make_chf

K = 12


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("w")
    pool, f, masks = head_pool(k=K, seed=5, strength=0.5)
    calls = []

    def fake_to_glb(chf, out, exe=None, timeout=600):
        c = ChfFile.load(chf)
        weights = {p: c.dna.weights(p) for p in c.dna.part_names if p in masks}
        if any(h >= K for w in weights.values() for h in w):
            raise starbreaker.StarBreakerError("HeadIdOutOfRange")
        calls.append(chf)
        meshes = glb_like(blend(pool, masks, weights), f)
        scene = trimesh.Scene()
        for m in meshes:
            tm = trimesh.Trimesh(m.vertices, m.faces, process=False)
            n = len(tm.faces)
            tm.visual.face_colors = np.tile([200, 150, 130, 255], (n, 1))
            # like StarBreaker: node names get a random per-export suffix
            g = m.name.split("|")[1]
            scene.add_geometry(tm, node_name=f"{g}_{np.random.randint(16**6):06x}", geom_name=g)
        scene.export(out)
        return out

    mp = pytest.MonkeyPatch()
    mp.setattr(starbreaker, "to_glb", fake_to_glb)
    mp.setattr(H, "LIBRARY_DIR", tmp / "library")
    mp.setattr(pipeline, "OUTPUT_DIR", tmp / "output")
    template = tmp / "template.chf"
    template.write_bytes(make_chf(head=0))
    yield dict(tmp=tmp, pool=pool, f=f, masks=masks, template=template, calls=calls)
    mp.undo()


def test_build_library(world):
    path = H.build_library(world["template"], log=print)
    lib = H.Library.load(path)
    assert lib.head_ids == list(range(K))
    assert lib.det.shape == (K, 468, 3) and lib.geo.shape == (K, 468, 3)
    assert lib.meta["forward"] == [0, 0, 1]
    world["lib"] = lib


def test_match_writes_valid_chf(world):
    lib = world["lib"]
    target_head = 7
    meshes = glb_like(world["pool"][target_head], world["f"])
    parts = [Part(m.vertices, m.faces, "eye" if "eye" in m.name else "skin") for m in meshes]
    photos = [render(parts, Camera(), y, size=720) for y in (-22, 1, 24)]
    res = pipeline.match(photos, world["template"], lib, name="Test Pilot")
    assert res.chf_path.exists() and res.chf_path.stat().st_size == 4096
    out = ChfFile.load(res.chf_path)
    assert res.fit.best_single_head == target_head
    tops = [max(out.dna.weights(p), key=out.dna.weights(p).get) for p in out.dna.part_names]
    assert sum(t == target_head for t in tops) >= len(tops) - 2
    # untouched template bytes outside the DNA
    t = ChfFile.load(world["template"])
    assert bytes(out.payload)[-100:] == bytes(t.payload)[-100:]
    # preview goes through (mocked) StarBreaker
    imgs = H.render_chf_preview(res.chf_path, lib)
    assert len(imgs) == 2 and imgs[0].shape == (480, 480, 3)


def test_app_functions(world, monkeypatch):
    import scfacematch.app as app
    lib = world["lib"]
    monkeypatch.setattr(app, "library_path", lambda t: H.library_path(t))
    meshes = glb_like(world["pool"][3], world["f"])
    parts = [Part(m.vertices, m.faces, "eye" if "eye" in m.name else "skin") for m in meshes]
    l, c, r = (render(parts, Camera(), y, size=600) for y in (-25, 0, 25))
    out = app.do_match(l, c, r, None, str(world["template"]), "UI test", 0.05, False, False,
                       "det", True, "Da", True)
    md, overlays, preview, heads_g, file_path, state = out
    assert "Gotovo" in md and len(overlays) == 3 and len(preview) == 2 and heads_g
    assert file_path.endswith(".chf")
    ui = app.build_ui()
    assert ui is not None


def test_head_parts_with_star_citizen_mesh_names(world):
    """Mesh list seen in a real 4.10 export: hair/helpers must not be drawn."""
    from scfacematch.heads import GlbMesh, head_parts
    base = glb_like(world["pool"][0], world["f"])
    head, eye_l, eye_r = base
    big = GlbMesh("m_hair_48|m_hair_48", head.vertices * 1.1, head.faces)  # bigger than head
    names = {
        "protos_human_male_face_t1_pu_head|protos_human_male_face_t1_pu_head": head,
        "protos_human_male_face_t1_pu_eyes_965d69|protos_human_male_face_t1_pu_eyes": eye_l,
        "protos_human_male_face_t1_pu_eyes_0fe313|protos_human_male_face_t1_pu_eyes_1": eye_r,
        "protos_human_male_face_t1_pu_eyedetails_f037ee|x_eyedetails": eye_l,
        "m_pcg_ball_mouth|m_pcg_ball_mouth": eye_l,
        "m_universal_scalp|m_universal_scalp": head,
        "protos_human_male_face_t1_pu_teeth|teeth": eye_r,
        "m_brows_003_e4eb06|m_brows_003": eye_l,
    }
    # lash cards: tiny but with more vertices than the head
    lv = np.repeat(eye_l.vertices * 0.2 + eye_l.vertices.mean(0) * 0.8, 40, axis=0)
    lashes = GlbMesh("m_lashes_2", lv, np.arange(len(lv) - len(lv) % 3).reshape(-1, 3))
    meshes = [GlbMesh(n, m.vertices, m.faces) for n, m in names.items()] + [big, lashes]
    dna = [m.name for m in meshes]  # in real exports nearly everything follows the DNA
    parts, dv = head_parts(meshes, dna, "")
    drawn = {p.name.split("|")[-1]: p.kind for p in parts}
    assert drawn == {"protos_human_male_face_t1_pu_head": "skin",
                     "protos_human_male_face_t1_pu_eyes": "eye",
                     "protos_human_male_face_t1_pu_eyes_1": "eye",
                     "m_lashes_2": "dark"}, drawn
    assert dv is head.vertices


def test_web_api_flow(world, monkeypatch, tmp_path):
    """New web UI backend: status -> analyze 3 photos -> generate -> install."""
    import io
    from fastapi.testclient import TestClient
    from PIL import Image
    import scfacematch.web as web
    lib_dir = H.LIBRARY_DIR
    monkeypatch.setattr(web, "LIBRARY_DIR", lib_dir)
    monkeypatch.setattr(web, "OUTPUT_DIR", pipeline.OUTPUT_DIR)
    game_chars = tmp_path / "CustomCharacters"
    game_chars.mkdir()
    monkeypatch.setattr(web, "find_templates", lambda: [world["template"]])
    monkeypatch.setattr(web, "custom_characters_dirs", lambda: [game_chars])
    monkeypatch.setattr(web, "library_file", lambda g: H.library_path(ChfFile.load(world["template"])))
    from scfacematch import blendmodel
    monkeypatch.setattr(blendmodel, "LIBRARY_DIR", H.LIBRARY_DIR)
    monkeypatch.setattr(starbreaker, "find_exe", lambda: "starbreaker.exe")
    c = TestClient(web.app)
    st = c.get("/api/status").json()
    assert st["templates"][0]["gender"] in ("M", "F")
    meshes = glb_like(world["pool"][5], world["f"])
    parts = [Part(m.vertices, m.faces, "eye" if "eye" in m.name else "skin") for m in meshes]
    files = {}
    for k, y in (("left", -25), ("front", 0), ("right", 25)):
        buf = io.BytesIO()
        Image.fromarray(render(parts, Camera(), y, size=600)).save(buf, "PNG")
        files[k] = (f"{k}.png", buf.getvalue(), "image/png")
    a = c.post("/api/analyze?gender=M", files=files)
    assert a.status_code == 200, a.text
    a = a.json()
    assert all(p["found"] for p in a["photos"].values())
    r = c.post("/api/generate", json={"session": a["session"], "template": str(world["template"]),
                                      "name": "Web test", "beard": True, "eye": "#336699",
                                      "refine": True}).json()
    import time
    for _ in range(900):            # fine-tuning now runs up to 600 tries
        j = c.get(f"/api/jobs/{r['job']}").json()
        if j["state"] != "running":
            break
        time.sleep(0.5)
    assert j["state"] == "done", j["log"][-5:]
    res = j["result"]
    assert res["file"].endswith(".chf") and res["groups"] and res["preview"]
    assert res["refine_gain"] is not None
    assert c.post(f"/api/characters/{res['file']}/install").status_code == 200
    assert (game_chars / res["file"]).exists()
    assert c.get(f"/api/characters/{res['file']}/download").status_code == 200
    assert c.get("/").status_code == 200


def test_web_generate_upgrades_old_library(world, monkeypatch, tmp_path):
    """A library built before per-angle views is rebuilt automatically."""
    import io, time
    from fastapi.testclient import TestClient
    from PIL import Image
    import scfacematch.web as web
    lp = H.library_path(ChfFile.load(world["template"]))
    d = dict(np.load(lp, allow_pickle=False))
    d.pop("views"); d.pop("view_yaws")
    np.savez_compressed(lp, **d)
    assert H.Library.load(lp).views is None
    monkeypatch.setattr(web, "LIBRARY_DIR", H.LIBRARY_DIR)
    monkeypatch.setattr(web, "OUTPUT_DIR", pipeline.OUTPUT_DIR)
    monkeypatch.setattr(web, "find_templates", lambda: [world["template"]])
    monkeypatch.setattr(web, "custom_characters_dirs", lambda: [tmp_path])
    monkeypatch.setattr(web, "library_file", lambda g: lp)
    monkeypatch.setattr(starbreaker, "find_exe", lambda: "starbreaker.exe")
    c = TestClient(web.app)
    meshes = glb_like(world["pool"][2], world["f"])
    parts = [Part(m.vertices, m.faces, "eye" if "eye" in m.name else "skin") for m in meshes]
    buf = io.BytesIO()
    Image.fromarray(render(parts, Camera(), 0, size=600)).save(buf, "PNG")
    a = c.post("/api/analyze?gender=M", files={"front": ("f.png", buf.getvalue(), "image/png")}).json()
    r = c.post("/api/generate", json={"session": a["session"], "template": str(world["template"]),
                                      "preview": False}).json()
    for _ in range(600):
        j = c.get(f"/api/jobs/{r['job']}").json()
        if j["state"] != "running":
            break
        time.sleep(0.2)
    assert j["state"] == "done", j["log"][-5:]
    assert any("pripremam ih ponovno" in line for line in j["log"])
    assert j["result"]["score"] is not None
    assert H.Library.load(lp).views is not None


def test_web_exit_rules(monkeypatch):
    import scfacematch.web as web
    monkeypatch.setitem(web._last_ping, "t", 100.0)
    monkeypatch.setitem(web._last_ping, "bye", None)
    assert not web.should_exit(110, False)            # pinged 10 s ago
    assert web.should_exit(116, False)                # silent > 15 s
    web._last_ping["bye"] = 101.0                     # tab closed
    assert not web.should_exit(104, False)            # grace period
    assert web.should_exit(105.5, False)              # gone after ~4 s
    assert not web.should_exit(105.5, True)           # never while working
    web._last_ping["t"] = 103.0                       # reload / other tab pinged
    assert not web.should_exit(106, False)


def test_blend_model_and_refine(world, monkeypatch):
    """Learn how the (fake) game blends parts; predict a new blend; fine-tune."""
    from scfacematch import blendmodel
    from scfacematch.refine import Evaluator, candidates_for, refine
    from scfacematch.views import AngleBank, fit_views
    monkeypatch.setattr(blendmodel, "LIBRARY_DIR", H.LIBRARY_DIR)
    lib = world["lib"]
    to_glb = starbreaker.to_glb       # the fake from the fixture
    m = blendmodel.build(world["template"], lib, lambda c: to_glb(c, c.with_suffix(".glb")),
                         H.load_glb, log=print)
    assert m.blend_check < 0.3, m.blend_check
    p = blendmodel.model_path(ChfFile.load(world["template"]))
    m.save(p)
    m2 = blendmodel.BlendModel.load(p)
    w = {q: {1: 0.5, 6: 0.5} for q in m2.part_names}
    assert m2.predict(w).shape == m.verts.shape[1:]
    # fine-tune from a deliberately wrong start: should reduce the photo error
    meshes = glb_like(world["pool"][6], world["f"])
    parts = [Part(x.vertices, x.faces, "eye" if "eye" in x.name else "skin") for x in meshes]
    from scfacematch.landmarks import Landmarker
    lm = Landmarker()
    photos = [lm.detect(render(parts, Camera(), y, size=700))[:, :2] for y in (-20, 0, 20)]
    yaws = [AngleBank(lib.views, lib.view_yaws).estimate_yaw(x) for x in photos]
    start = {q: {2: 1.0} for q in m2.part_names}
    ev = Evaluator(m2, lib, photos, yaws, lm)
    best, e0, e1 = refine(ev, start, candidates_for(lib, photos, yaws, start), max_evals=40)
    assert e1 < e0
    # with a profile photo the side outline of each candidate is compared too
    from scfacematch.profile import ProfileTerm
    lib2 = H.Library.load(H.library_path(ChfFile.load(world["template"])))
    assert lib2.meta.get("profile_frame")
    term = ProfileTerm(lib2.profiles, lib2.head_ids)
    assert term.read(render(parts, Camera(), 90, size=700))["found"]
    evp = Evaluator(m2, lib2, photos, yaws, lm, profile=term)
    assert evp.profile is not None
    e_lm, e_all = ev.error(best), evp.error(best)
    assert np.isfinite(e_all) and e_all > e_lm


def test_profile_outline(world):
    """Side-profile photo: outline found, mirrored photos work, front photo rejected."""
    from scfacematch.profile import NOT_PROFILE_COST, ProfileTerm
    lib = H.Library.load(H.library_path(ChfFile.load(world["template"])))
    assert lib.profiles is not None and lib.profiles.shape[0] == len(lib.head_ids)
    meshes = glb_like(world["pool"][4], world["f"])
    parts = [Part(m.vertices, m.faces, "eye" if "eye" in m.name else "skin") for m in meshes]
    side = render(parts, Camera(), 90, size=700)
    costs = []
    for img in (side, np.ascontiguousarray(side[:, ::-1])):
        t = ProfileTerm(lib.profiles, lib.head_ids)
        info = t.read(img)
        assert info["found"] and info["cost"] < NOT_PROFILE_COST, info.get("cost")
        assert np.isfinite(t.photo[t.segs["Nose"]]).mean() > 0.8
        costs.append(info["cost"])
    front = ProfileTerm(lib.profiles, lib.head_ids).read(render(parts, Camera(), 0, size=700))
    assert not front["found"] or front["cost"] > max(costs)
