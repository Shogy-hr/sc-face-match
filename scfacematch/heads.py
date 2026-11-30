"""Build the head library: landmarks of every DNA head in the game.

For each head id the template character gets that head on all face parts
(100%), StarBreaker exports it to .glb from the game files, we render the
bare head from three angles and run the same face landmarker that is used on
the photos. Using the same pipeline on both sides cancels most systematic
errors of the landmarker.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry as g
from .chf import ChfFile
from .config import LIBRARY_DIR, load_config
from .landmarks import Landmarker, NoFaceFound
from .render import Camera, Part, View, render, surface_points, to_camera_frame
from . import calib

YAWS = (-30.0, 0.0, 30.0)
# Every head is also rendered at these angles so each photo can be compared
# with the heads seen from the same angle (see views.py).
YAW_GRID = (-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0)
ORIENTATIONS = [  # (up, forward) candidates for the exported glb
    ((0, 1, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, -1)),
    ((0, 0, 1), (0, -1, 0)), ((0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0)), ((0, 1, 0), (-1, 0, 0)),
]


# ── glb loading ─────────────────────────────────────────────────────────────
@dataclass
class GlbMesh:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    face_colors: np.ndarray | None = None


def _face_colors(geom) -> np.ndarray | None:
    """Per-face colour sampled from the base-colour texture, if there is one."""
    try:
        vis = geom.visual
        uv = getattr(vis, "uv", None)
        mat = getattr(vis, "material", None)
        tex = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if uv is None or tex is None:
            return None
        img = np.asarray(tex.convert("RGB"), dtype=np.uint8)
        h, w = img.shape[:2]
        fuv = np.asarray(uv)[np.asarray(geom.faces)].mean(1)
        x = np.clip((fuv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
        y = np.clip((1 - fuv[:, 1] % 1.0) * (h - 1), 0, h - 1).astype(int)
        cols = img[y, x]
        if not 40 < cols.mean() < 245:   # not a usable albedo map
            return None
        return cols
    except Exception:
        return None


def load_glb(path: Path) -> list[GlbMesh]:
    import trimesh
    scene = trimesh.load(str(path), force="scene", process=False)
    out = []
    seen: dict[str, int] = {}
    for node in sorted(scene.graph.nodes_geometry):
        transform, geom_name = scene.graph[node]
        geom = scene.geometry[geom_name]
        if not hasattr(geom, "faces") or len(geom.faces) == 0:
            continue
        v = trimesh.transform_points(np.asarray(geom.vertices, dtype=np.float64), transform)
        # Node names carry a random per-export suffix (e.g. "_10330b"); the
        # mesh name is stable, so that is what identifies a part across heads.
        key = _stable(geom_name)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key = f"{key}#{seen[key]}"
        out.append(GlbMesh(key, v, np.asarray(geom.faces), _face_colors(geom)))
    return out


def _stable(name: str) -> str:
    """Drop trimesh/StarBreaker uniqueness suffixes like '_10330b' or '_1'... only hex ids."""
    name = name.split("|")[-1]
    return re.sub(r"_[0-9a-f]{6}$", "", name)


def find_dna_meshes(a: list[GlbMesh], b: list[GlbMesh]) -> list[str]:
    """Names of meshes whose shape changes between two different heads."""
    bmap = {m.name: m for m in b}
    names = []
    for m in a:
        o = bmap.get(m.name)
        if o is not None and o.vertices.shape == m.vertices.shape:
            scale = np.ptp(m.vertices, axis=0).max() + 1e-9
            if np.abs(o.vertices - m.vertices).max() / scale > 1e-4:
                names.append(m.name)
    return names


# Helper meshes that are never drawn: hair/beard follow the DNA but cover the
# face, "pcg_ball" meshes are procedural placement helpers, and the eye
# detail / occlusion shells are transparent in game but opaque here.
ALWAYS_SKIP = re.compile(r"pcg_ball|teeth|tongue|eyedetail|occlusion|shadow|tear|brow|"
                         r"hair|beard|stubble|scalp|helmet", re.I)


def main_head(meshes: list[GlbMesh], dna_names: list[str]) -> GlbMesh:
    """The face/head skin mesh.

    Prefer a DNA mesh named like "..._head" (e.g. protos_human_male_face_t1_pu_head);
    otherwise the physically largest one that is not hair, lashes, eyes etc.
    Vertex count is no guide: lash cards have more vertices than the head.
    """
    def size(m):
        return float(np.linalg.norm(np.ptp(m.vertices, axis=0)))

    dna = [m for m in meshes if m.name in dna_names]
    ok = [m for m in dna if not ALWAYS_SKIP.search(m.name)
          and not re.search(r"lash|eye", m.name, re.I)]
    named = [m for m in ok if re.search(r"(^|_)head($|_|#)", m.name, re.I)]
    for group in (named, ok, dna):
        if group:
            return max(group, key=size)
    raise RuntimeError("Nema DNA mesheva")


def head_parts(meshes: list[GlbMesh], dna_names: list[str], exclude: str):
    """Pick what to draw: the head skin plus eyes, brows and lashes near it."""
    head = main_head(meshes, dna_names)
    lo, hi = head.vertices.min(0), head.vertices.max(0)
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    rx = re.compile(exclude, re.I) if exclude else None
    parts = []
    for m in meshes:
        n = m.name.lower()
        if m is not head:
            if ALWAYS_SKIP.search(n) or (rx and rx.search(n)):
                continue
            c = (m.vertices.min(0) + m.vertices.max(0)) / 2
            size = np.ptp(m.vertices, axis=0).max()
            if not (np.all(c > lo) and np.all(c < hi)) or size > (hi - lo).max() * 0.6:
                continue
        if m is head:
            kind = "skin"
        elif "eye" in n and not any(k in n for k in ("lash", "brow", "lid")):
            kind = "eye"
        elif any(k in n for k in ("brow", "lash")):
            kind = "dark"
        else:
            kind = "skin"
        parts.append(Part(m.vertices, m.faces, kind, m.name, m.face_colors))
    return parts, head.vertices


def frame_of(dna_v: np.ndarray, cam: Camera):
    """Centre/radius framing the face part of the head mesh."""
    from .render import basis
    right, up, _ = basis(cam)
    h = dna_v @ up
    top, bottom = h.max(), h.min()
    # The head mesh includes the neck: start from the top ~75%, then apply
    # the correction measured on the first head (see fit_frame).
    face = dna_v[h > top - (top - bottom) * 0.75] if (top - bottom) > 0 else dna_v
    center = (face.min(0) + face.max(0)) / 2
    radius = np.linalg.norm(face - center, axis=1).max() * 0.8
    dx, dy, scale = cam.frame
    center = center + right * dx * radius - up * dy * radius
    return center, radius * scale


def fit_frame(parts, dna_v, cam: Camera, lm: Landmarker, size=640, log=print) -> Camera:
    """Move/zoom so forehead-to-chin fills ~62% of the frame, centred."""
    from dataclasses import replace
    for _ in range(3):
        center, radius = frame_of(dna_v, cam)
        img = render(parts, cam, 0, size=size, center=center, radius=radius)
        try:
            pts = lm.detect(img)
        except NoFaceFound:
            break
        x0, y0 = pts[:, :2].min(0)
        x1, y1 = pts[:, :2].max(0)
        dx, dy, scale = cam.frame
        k = 1.15 / (size / 2) * scale   # image px -> units of the base radius
        dx += ((x0 + x1) / 2 - size / 2) * k
        dy += ((y0 + y1) / 2 - size / 2) * k
        scale *= float(np.clip((y1 - y0) / (0.62 * size), 0.6, 1.6))
        cam = replace(cam, frame=(float(dx), float(dy), float(scale)))
    log(f"Kadar: pomak ({cam.frame[0]:+.2f}, {cam.frame[1]:+.2f}), zoom {cam.frame[2]:.2f}")
    return cam


def landmarks_for(parts, dna_v, cam, lm: Landmarker, size=640, debug_dir=None, tag="",
                  grid=YAW_GRID):
    """Landmarks of one head.

    Returns (fused 3D landmarks from the -30/0/+30 views, frontal render,
    (len(grid), 468, 2) image landmarks per grid angle - NaN where no face).
    """
    center, radius = frame_of(dna_v, cam)
    per_yaw = np.full((len(grid), 468, 2), np.nan, dtype=np.float32)
    fuse, frontal = [], None
    for j, yaw in enumerate(grid):
        img = render(parts, cam, yaw, size=size, center=center, radius=radius)
        if yaw == 0:
            frontal = img
        try:
            pts = lm.detect(img)
        except NoFaceFound:
            if debug_dir and yaw in YAWS:
                _save_debug(debug_dir, tag, yaw, img, None)
            if yaw == 0:
                raise
            continue
        per_yaw[j] = pts[:, :2]
        if yaw in YAWS:
            fuse.append(pts)
            if debug_dir:
                _save_debug(debug_dir, tag, yaw, img, pts)
    return g.fuse_views(fuse), frontal, per_yaw


def _save_debug(debug_dir, tag, yaw, img, pts):
    import cv2
    from .landmarks import draw_landmarks
    out = draw_landmarks(img, pts) if pts is not None else img
    name = f"{tag}_yaw{int(yaw):+d}{'' if pts is not None else '_NOFACE'}.png"
    cv2.imwrite(str(Path(debug_dir) / name), out[..., ::-1])


def detect_orientation(parts, dna_v, lm: Landmarker) -> Camera:
    best = None
    for up, fwd in ORIENTATIONS:
        cam = Camera(np.array(up, float), np.array(fwd, float))
        center, radius = frame_of(dna_v, cam)
        img = render(parts, cam, 0, center=center, radius=radius)
        try:
            pts = lm.detect(img)
        except NoFaceFound:
            continue
        # right way up: eyes above mouth (image y grows downwards)
        if pts[[33, 263], 1].mean() > pts[[13, 14], 1].mean():
            continue
        # not the inside of a hollow mask: the nose tip must be nearer than the eyes
        hits = surface_points(parts, cam, 0, pts[[1, 33, 263], :2], 640, center, radius)
        if any(h is None for h in hits):
            continue
        view = View(parts, cam, 0, 640, center, radius, 2)
        z = [view.cam_space((np.asarray(bc) @ parts[pi].vertices[vids])[None])[0, 2]
             for pi, vids, bc in hits]
        if z[0] >= (z[1] + z[2]) / 2:
            continue
        sym = g._asymmetry(g.normalize(pts))
        if best is None or sym < best[0]:
            best = (sym, cam)
    if best is None:
        raise RuntimeError("Na renderu glave nije pronađeno lice ni u jednoj orijentaciji. "
                           "Pokreni s --debug i pošalji slike iz library/debug.")
    return best[1]


def landmark_correspondence(parts, dna_v, cam, lm: Landmarker, size=640):
    """Which mesh triangle (and where on it) each of the 468 landmarks sits.

    Detected once on a reference head; since every DNA head shares the same
    mesh topology, the same (mesh, triangle, barycentric) gives the exact
    3D landmark on every other head - no detector noise.
    """
    center, radius = frame_of(dna_v, cam)
    head_c = dna_v.mean(0)
    best = [None] * 468
    best_vis = np.full(468, -np.inf)
    for yaw in YAWS:
        img = render(parts, cam, yaw, size=size, center=center, radius=radius)
        try:
            pts = lm.detect(img)
        except NoFaceFound:
            continue
        view = View(parts, cam, yaw, size, center, radius, 2)
        hits = surface_points(parts, cam, yaw, pts[:, :2], size, center, radius)
        for i, hit in enumerate(hits):
            if hit is None:
                continue
            pi, vids, bc = hit
            tri = parts[pi].vertices[vids]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n /= np.linalg.norm(n) + 1e-12
            if n @ (bc @ tri - head_c) < 0:
                n = -n
            vis = -(view.m @ n)[2]
            if vis > best_vis[i]:
                best_vis[i] = vis
                best[i] = (parts[pi].name, vids.tolist(), bc.tolist())
    missing = [i for i, b in enumerate(best) if b is None]
    if len(missing) > 468 * 0.25:
        raise RuntimeError(f"{len(missing)} točaka lica nije na meshu glave")
    if missing:
        found = [i for i in range(468) if best[i] is not None]
        for i in missing:  # borrow the nearest index that worked
            best[i] = best[min(found, key=lambda j: abs(j - i))]
    return best


def geo_landmarks(meshes, corr, cam) -> np.ndarray | None:
    """Exact 3D landmarks of one head, in image-like axes (x right, y down)."""
    by_name = {m.name: m.vertices for m in meshes}
    try:
        pts = np.array([np.asarray(bc) @ by_name[name][vids] for name, vids, bc in corr])
    except (KeyError, IndexError):
        return None  # mesh changed between heads
    return pts @ to_camera_frame(cam).T


# ── library ─────────────────────────────────────────────────────────────────
def pure_head_chf(template: ChfFile, head_id: int) -> bytes:
    t = ChfFile.from_bytes(template.to_bytes())
    for p in t.dna.part_names:
        t.set_part(p, [(65535, head_id), (0, head_id), (0, head_id), (0, head_id)])
    return t.to_bytes()


def library_path(template: ChfFile) -> Path:
    """One library per game version (LIVE/PTU may have different heads) and gender."""
    from .config import active_channel
    return LIBRARY_DIR / f"heads_{active_channel()}_{template.dna.gender_hash:08x}.npz"


def process_heads(head_source, dna_names, exclude, lm: Landmarker, log=print,
                  debug_dir=None):
    """head_source yields (head_id, meshes). Returns library arrays."""
    from . import profile as prof
    ids, lms, geos, thumbs, grids, profiles = [], [], [], [], [], []
    cam = corr = None
    pframe = None
    for h, meshes in head_source:
        parts, dv = head_parts(meshes, dna_names, exclude)
        if cam is None:
            log("Dijelovi koje crtam: " + ", ".join(f"{p.name}[{p.kind}]" for p in parts))
            cam = detect_orientation(parts, dv, lm)
            log(f"Orijentacija: gore={cam.up.tolist()} naprijed={cam.forward.tolist()}")
            cam = fit_frame(parts, dv, cam, lm, log=log)
            try:
                corr = landmark_correspondence(parts, dv, cam, lm)
            except RuntimeError as e:
                # Only the experimental "geo" mode needs this; carry on without it.
                log(f"Napomena: točna 3D geometrija točaka nije dostupna ({e}); "
                    "koristim samo zadani način.")
                corr = None
            pframe = frame_of(dv, cam)      # same framing for every head's profile
            first_debug = Path(debug_dir) if debug_dir else LIBRARY_DIR / "debug"
            first_debug.mkdir(parents=True, exist_ok=True)
        try:
            dd = debug_dir or (first_debug if not ids else None)  # always keep the first head
            L, front, grid_pts = landmarks_for(parts, dv, cam, lm, debug_dir=dd, tag=f"head{h:03d}")
        except NoFaceFound:
            log(f"  glava {h}: lice nije prepoznato na renderu, preskačem")
            continue
        geo = geo_landmarks(meshes, corr, cam) if corr else None
        if corr and geo is None:
            log(f"  glava {h}: mesh se razlikuje od prve glave - bez točne geometrije")
            corr = None
            geos = [x for x in lms]  # fall back to det for every head
        geos.append(geo if geo is not None else L)
        ids.append(h)
        lms.append(L)
        grids.append(grid_pts)
        profiles.append(prof.head_curve(parts, cam, *pframe))
        thumbs.append(_thumb(front))
        log(f"  glava {h}: OK")
    if len(ids) < 2:
        raise RuntimeError("Premalo glava u knjižnici.")
    cal = calib.calibrate(np.stack(lms), np.stack(geos))
    cal["geo_available"] = corr is not None
    if corr is not None:
        log(f"Kalibracija detektora: kvaliteta {calib.quality(cal):.2f} (0-1, više je bolje)")
    cal["views"] = np.stack(grids)
    cal["profiles"] = np.stack(profiles)
    cal["profile_frame"] = [*map(float, pframe[0]), float(pframe[1])]
    return ids, np.stack(lms), np.stack(geos), np.stack(thumbs), cal, cam


def build_library(template_path: Path, log=print, progress=None, force=False,
                  debug=False, max_heads=256) -> Path:
    from .starbreaker import StarBreakerError, to_glb

    cfg = load_config()
    template = ChfFile.load(template_path)
    gid = f"{template.dna.gender_hash:08x}"
    from .config import active_channel
    work = LIBRARY_DIR / "work" / active_channel() / gid
    work.mkdir(parents=True, exist_ok=True)
    debug_dir = LIBRARY_DIR / "debug" if debug else None
    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)

    def glb_for(h):
        out = work / f"head_{h:03d}.glb"
        if out.exists() and not force:
            return out
        chf = work / f"head_{h:03d}.chf"
        chf.write_bytes(pure_head_chf(template, h))
        return to_glb(chf, out)

    log("Izvozim prve dvije glave da pronađem DNA mesh ...")
    t0 = time.time()
    try:
        m0, m1 = load_glb(glb_for(0)), load_glb(glb_for(1))
    except StarBreakerError as e:
        raise RuntimeError(f"StarBreaker nije uspio izvesti glavu: {e}") from e
    dna_names = find_dna_meshes(m0, m1)
    if not dna_names:
        names = ", ".join(f"{m.name}({len(m.vertices)})" for m in m0)
        raise RuntimeError("Glave 0 i 1 izgledaju identično - ne mogu naći DNA mesh. "
                           f"Meshevi u glb: {names}")
    log(f"DNA mesh: {', '.join(dna_names)}  ({time.time() - t0:.0f}s po 2 glave)")

    def source():
        fails, h = 0, 0
        while h < max_heads:
            try:
                yield h, (m0 if h == 0 else m1 if h == 1 else load_glb(glb_for(h)))
                fails = 0
            except StarBreakerError as e:
                fails += 1
                log(f"  glava {h}: nema je ({str(e).splitlines()[-1][:120]})")
                if fails >= 3:
                    return
            if progress:
                progress(h)
            h += 1

    ids, lms, geos, thumbs, cal, cam = process_heads(
        source(), dna_names, cfg["exclude_mesh_regex"], Landmarker(), log, debug_dir)
    out = library_path(template)
    meta = {
        "gender_hash": gid, "template": str(template_path), "dna_meshes": dna_names,
        "up": cam.up.tolist(), "forward": cam.forward.tolist(), "frame": list(cam.frame),
        "profile_frame": cal.get("profile_frame"),
        "part_count": template.dna.part_count, "built": time.strftime("%Y-%m-%d %H:%M"),
        "exclude": cfg["exclude_mesh_regex"],
    }
    save_library(out, ids, lms, geos, thumbs, cal, meta)
    log(f"Gotovo: {len(ids)} glava spremljeno u {out.name}")
    return out


def _thumb(img, size=160):
    import cv2
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def save_library(path, ids, det, geo, thumbs, cal, meta):
    meta = dict(meta, calib_corr=cal["corr"], calib_quality=calib.quality(cal),
                geo_available=bool(cal.get("geo_available", True)))
    extra = {}
    if "views" in cal:
        extra = {"views": cal["views"].astype(np.float32), "view_yaws": np.array(YAW_GRID)}
    if "profiles" in cal:
        extra["profiles"] = cal["profiles"].astype(np.float32)
    np.savez_compressed(path, head_ids=np.array(ids), det=det, geo=geo, thumbs=thumbs,
                        cal_geo_mean=cal["geo_mean"], cal_det_mean=cal["det_mean"],
                        cal_beta=cal["beta"], meta=json.dumps(meta), **extra)


@dataclass
class Library:
    head_ids: list[int]
    det: np.ndarray       # what the landmarker sees on each head (K,468,3)
    geo: np.ndarray       # where those landmarks really are on each mesh
    thumbs: np.ndarray
    cal: dict
    meta: dict
    views: np.ndarray | None = None      # (K, n_yaws, 468, 2) image landmarks
    view_yaws: np.ndarray | None = None
    profiles: np.ndarray | None = None   # (K, rows) front edge seen from the side

    @classmethod
    def load(cls, path: Path) -> "Library":
        d = np.load(path, allow_pickle=False)
        cal = {"geo_mean": d["cal_geo_mean"], "det_mean": d["cal_det_mean"],
               "beta": d["cal_beta"]}
        views = d["views"] if "views" in d.files else None
        yaws = d["view_yaws"] if "view_yaws" in d.files else None
        profiles = d["profiles"] if "profiles" in d.files else None
        return cls([int(x) for x in d["head_ids"]], d["det"], d["geo"], d["thumbs"],
                   cal, json.loads(str(d["meta"])), views, yaws, profiles)

    def thumb(self, head_id: int):
        return self.thumbs[self.head_ids.index(head_id)]


def render_chf_preview(chf_path: Path, lib: Library, yaws=(0.0, 30.0)) -> list[np.ndarray]:
    """Render a .chf exactly as the game shapes it (needs StarBreaker)."""
    from .starbreaker import to_glb
    glb = to_glb(chf_path, chf_path.with_suffix(".preview.glb"))
    meshes = load_glb(glb)
    parts, dv = head_parts(meshes, lib.meta["dna_meshes"], lib.meta.get("exclude", ""))
    # Also show the template's hair and beard, so a bald template is obvious
    # before the character goes into the game.
    from scipy.spatial import cKDTree
    lo, hi = dv.min(0), dv.max(0)
    pad = (hi - lo) * 0.25
    skin = cKDTree(dv)
    size = float(np.linalg.norm(hi - lo))
    for m in meshes:
        n = m.name.lower()
        if not re.search(r"hair|beard", n) or "scalp" in n:
            continue
        c0 = (m.vertices.min(0) + m.vertices.max(0)) / 2
        if not (np.all(c0 > lo - pad) and np.all(c0 < hi + pad)):
            continue
        # Stubble and brow layers are alpha-textured cards lying on the skin;
        # without textures they would paint the face. Keep real volume only.
        used = m.vertices[np.unique(m.faces)]      # primitives share vertex buffers
        d, _ = skin.query(used[:: max(1, len(used) // 2000)])
        if np.percentile(d, 75) < 0.006 * size:
            continue
        parts.append(Part(m.vertices, m.faces, "hair", m.name))
    cam = Camera(np.array(lib.meta["up"], float), np.array(lib.meta["forward"], float),
                 tuple(lib.meta.get("frame", (0.0, 0.0, 1.0))))
    c, r = frame_of(dv, cam)
    return [render(parts, cam, y, size=480, center=c, radius=r * 1.12) for y in yaws]
