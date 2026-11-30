"""A learned model of how the game blends DNA heads, so any blend can be built
and rendered here in a fraction of a second.

Star Citizen blends heads through the face rig: every head moves the face
joints, each face part (nose, mouth, ...) drives some joints, and the skin
follows the joints. Translations combine linearly, so per vertex

    V(w) ~= sum_p  m_p(v) * sum_k w[p,k] * V_k(v)   (+ remainder * global blend)

where V_k are the pure heads and m_p(v) is how much face part p moves vertex v.
The masks m_p are measured once per gender: StarBreaker exports a base head A
with a single part p swapped to head B; then  V - V_A = m_p (V_B - V_A).
Two random blends exported by StarBreaker check how well the model predicts
the game ("blend_check": relative error, lower is better).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chf import ChfFile, quantize
from .config import LIBRARY_DIR, active_channel
from .render import Part


def model_path(template: ChfFile) -> Path:
    return LIBRARY_DIR / f"blend_{active_channel()}_{template.dna.gender_hash:08x}.npz"


@dataclass
class BlendModel:
    head_ids: list[int]
    names: list[str]
    kinds: list[str]
    faces: list[np.ndarray]        # per part, indices into that part's vertex range
    offsets: np.ndarray            # (n_parts+1,) vertex ranges in the stacked array
    verts: np.ndarray              # (K, N, 3) pure heads
    masks: np.ndarray              # (P, N) per face part
    part_names: list[str]
    blend_check: float

    # ── building meshes ────────────────────────────────────────────────────
    def predict(self, weights: dict[str, dict[int, float]]) -> np.ndarray:
        """(N, 3) vertices for per-part head weights {part: {head_id: w}}."""
        idx = {h: i for i, h in enumerate(self.head_ids)}
        k = len(self.head_ids)
        out = np.zeros(self.verts.shape[1:], dtype=np.float64)
        gw = np.zeros(k)
        for pi, p in enumerate(self.part_names):
            w = np.zeros(k)
            for h, x in weights.get(p, {}).items():
                w[idx[h]] = x
            if w.sum() <= 0:
                continue
            w /= w.sum()
            gw += w
            nz = np.nonzero(w)[0]
            out += self.masks[pi][:, None] * np.tensordot(w[nz], self.verts[nz], axes=1)
        rest = np.clip(1 - self.masks.sum(0), 0, 1)
        if gw.sum() > 0:
            gw /= gw.sum()
            nz = np.nonzero(gw)[0]
            out += rest[:, None] * np.tensordot(gw[nz], self.verts[nz], axes=1)
        return out

    def parts(self, verts: np.ndarray) -> list[Part]:
        return [Part(verts[self.offsets[i]:self.offsets[i + 1]], self.faces[i], self.kinds[i], n)
                for i, n in enumerate(self.names)]

    def head_vertices(self, verts: np.ndarray) -> np.ndarray:
        return verts[self.offsets[0]:self.offsets[1]]       # part 0 is the head skin

    # ── io ─────────────────────────────────────────────────────────────────
    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, head_ids=np.array(self.head_ids), offsets=self.offsets,
            verts=self.verts.astype(np.float32), masks=self.masks.astype(np.float16),
            faces=np.concatenate(self.faces).astype(np.int32),
            face_counts=np.array([len(f) for f in self.faces]),
            meta=json.dumps({"names": self.names, "kinds": self.kinds,
                             "part_names": self.part_names, "blend_check": self.blend_check}))

    @classmethod
    def load(cls, path: Path) -> "BlendModel":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        faces = np.split(d["faces"], np.cumsum(d["face_counts"])[:-1])
        return cls([int(x) for x in d["head_ids"]], meta["names"], meta["kinds"], faces,
                   d["offsets"], d["verts"].astype(np.float64), d["masks"].astype(np.float64),
                   meta["part_names"], float(meta["blend_check"]))


def _stack(meshes, names):
    by = {m.name: m for m in meshes}
    vs, fs = [], []
    for n in names:
        m = by[n]
        used = np.unique(m.faces)
        remap = -np.ones(len(m.vertices), dtype=np.int64)
        remap[used] = np.arange(len(used))
        vs.append(m.vertices[used])
        fs.append(remap[m.faces])
    return vs, fs


def build(template_path: Path, lib, glb_for, load_glb, log=print, progress=None,
          n_check=2, seed=7) -> BlendModel:
    """glb_for(chf_path) -> exported glb path (StarBreaker)."""
    from .heads import head_parts
    tpl = ChfFile.load(template_path)
    work = LIBRARY_DIR / "work" / active_channel() / f"{tpl.dna.gender_hash:08x}"
    parts_names = tpl.dna.part_names
    dna_names = lib.meta["dna_meshes"]
    exclude = lib.meta.get("exclude", "")

    def mesh_of(path):
        meshes = load_glb(path)
        parts, _ = head_parts(meshes, dna_names, exclude)
        return meshes, parts

    # topology from the first head: head skin first, then eyes/lashes
    m0, p0 = mesh_of(work / f"head_{lib.head_ids[0]:03d}.glb")
    _, head_v = head_parts(m0, dna_names, exclude)
    p0.sort(key=lambda p: p.vertices is not head_v)        # head skin first
    names = [p.name for p in p0]
    kinds = [p.kind for p in p0]
    log("Učitavam glave za model miješanja ...")
    verts, faces = [], None
    for h in lib.head_ids:
        meshes, _ = mesh_of(work / f"head_{h:03d}.glb")
        vs, fs = _stack(meshes, names)
        faces = faces or fs
        verts.append(np.concatenate(vs))
    verts = np.stack(verts)
    sizes = [len(v) for v in _stack(m0, names)[0]]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    k, n, _ = verts.shape

    # base head A = most average; B1/B2 = far from A (big differences, stable masks)
    mean = verts.mean(0)
    d_mean = np.sqrt(((verts - mean) ** 2).sum(2).mean(1))
    a = int(np.argmin(d_mean))
    d_a = np.sqrt(((verts - verts[a]) ** 2).sum(2).mean(1))
    order = np.argsort(-d_a)
    bs = [int(order[0]), int(order[1])]
    hid = lib.head_ids
    log(f"Učim kako igra miješa dijelove lica (osnova glava {hid[a]}, usporedba {hid[bs[0]]} i {hid[bs[1]]}) ...")

    mdir = work / "blendmodel"
    mdir.mkdir(parents=True, exist_ok=True)
    num = np.zeros((len(parts_names), n))
    den = np.zeros((len(parts_names), n))
    total = len(parts_names) * len(bs) + n_check
    done = 0
    for b in bs:
        dvb = verts[b] - verts[a]
        for pi, p in enumerate(parts_names):
            c = ChfFile.from_bytes(tpl.to_bytes())
            for q in parts_names:
                c.set_part(q, quantize({hid[b] if q == p else hid[a]: 1.0}))
            chf = mdir / f"swap_{hid[a]}_{hid[b]}_{p}.chf"
            c.save(chf)
            meshes, _ = mesh_of(glb_for(chf))
            v = np.concatenate(_stack(meshes, names)[0])
            num[pi] += ((v - verts[a]) * dvb).sum(1)
            den[pi] += (dvb * dvb).sum(1)
            done += 1
            if progress:
                progress(done, total)
    masks = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    masks = np.clip(masks, 0, 1.2)
    s = masks.sum(0)
    over = s > 1
    masks[:, over] /= s[over]

    model = BlendModel(hid, names, kinds, faces, offsets, verts, masks, list(parts_names), 0.0)

    # check against real game blends
    rng = random.Random(seed)
    errs = []
    for i in range(n_check):
        w = {}
        for p in parts_names:
            hs = rng.sample(hid, 3)
            x = np.array([rng.random() + 0.2 for _ in hs])
            w[p] = {h: float(v) for h, v in zip(hs, x / x.sum())}
        c = ChfFile.from_bytes(tpl.to_bytes())
        for p in parts_names:
            c.set_part(p, quantize(w[p]))
        chf = mdir / f"check_{i}.chf"
        c.save(chf)
        meshes, _ = mesh_of(glb_for(chf))
        actual = np.concatenate(_stack(meshes, names)[0])
        real_w = {p: c.dna.weights(p) for p in parts_names}
        pred = model.predict(real_w)
        sl = slice(offsets[0], offsets[1])
        e = np.sqrt(((pred[sl] - actual[sl]) ** 2).sum(1).mean())
        spread = np.sqrt(((actual[sl] - mean[sl]) ** 2).sum(1).mean())
        errs.append(e / max(spread, 1e-9))
        done += 1
        if progress:
            progress(done, total)
    model.blend_check = float(np.mean(errs)) if errs else 0.0
    log(f"Model miješanja: odstupanje od igre {model.blend_check:.0%} "
        "(ispod ~25% je dobro za fino podešavanje)")
    return model
