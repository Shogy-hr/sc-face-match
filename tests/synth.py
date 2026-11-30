"""Synthetic helpers: fake CHF files and a fake 'DNA head pool' built from
MediaPipe's canonical face mesh, so the pipeline can be tested without the game."""
import struct
from pathlib import Path
import numpy as np
import zstandard
from scfacematch.chf import crc32c, DNA_MAGIC, MAGIC, CHF_SIZE
from scfacematch import geometry as g

CANON = Path(__file__).parent / "data" / "canonical_face_model.obj"


def make_chf(part_count=13, male_version=8, head=3, trailer=b"REST-OF-CHARACTER" * 20):
    dna = struct.pack("<IIII", DNA_MAGIC, 0x11223344, 0x55667788, 0)
    dna += struct.pack("<HHHH", part_count, 4, 0, 60)
    for i in range(part_count * 4):
        dna += struct.pack("<HH", 65535 if i < part_count else 0, head)
    payload = struct.pack("<II", 2, male_version) + bytes(range(32))
    payload += struct.pack("<Q", len(dna)) + dna + trailer
    comp = zstandard.ZstdCompressor(level=1).compress(payload)
    out = bytearray(CHF_SIZE)
    struct.pack_into("<HBBII", out, 0, MAGIC, 7, 0, 0, len(comp))
    struct.pack_into("<I", out, 12, len(payload))
    out[16:16 + len(comp)] = comp
    struct.pack_into("<I", out, 4, crc32c(bytes(out[16:])))
    return bytes(out)


def load_canon():
    v, f = [], []
    for line in CANON.read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            f.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(v), np.array(f)


def region_masks(v):
    """Soft per-part masks over canonical vertices (vertex i == landmark i)."""
    masks = {}
    for p, idx in g.REGIONS.items():
        c = v[idx].mean(0)
        spread = np.linalg.norm(v[idx] - c, axis=1).max() + 1.0
        d = np.linalg.norm(v - c, axis=1)
        m = np.exp(-(d / spread) ** 2 * 6)
        m[idx] = 1.0
        masks[p] = m
    return masks


def head_pool(k=16, seed=0, strength=0.9):
    rng = np.random.default_rng(seed)
    v, f = load_canon()
    masks = region_masks(v)
    heads = []
    for _ in range(k):
        h = v.copy()
        for p, m in masks.items():
            disp = rng.normal(0, strength, 3) * np.array([1.0, 1.0, 0.6])
            scale = 1 + rng.normal(0, 0.08)
            c = v[g.REGIONS[p]].mean(0)
            h += m[:, None] * (disp + (v - c) * (scale - 1))
        heads.append(h)
    return np.stack(heads), f, masks


def blend(heads, masks, weights):
    """weights: part -> {head_index: w}. Vertex-level blend like the game."""
    k, n, _ = heads.shape
    acc = np.zeros((n, 3)); tot = np.zeros(n)
    for p, m in masks.items():
        w = np.zeros(k)
        for i, x in weights[p].items():
            w[i] = x
        acc += m[:, None] * np.tensordot(w, heads, axes=1)
        tot += m
    base = heads.mean(0)
    tot_c = tot + 0.05
    return (acc + 0.05 * base) / tot_c[:, None]


def glb_like(v, f, iterations=2):
    """A synthetic 'exported head': smooth skin mesh + two eyeballs."""
    import trimesh
    from scfacematch.heads import GlbMesh
    vs, fs = trimesh.remesh.subdivide_loop(v, f, iterations=iterations)
    meshes = [GlbMesh("node0|head_skin", np.asarray(vs), np.asarray(fs))]
    for name, idx in (("eye_l", g.REGIONS["EyeLeft"]), ("eye_r", g.REGIONS["EyeRight"])):
        c = v[idx].mean(0)
        r = np.ptp(v[idx][:, 0]) * 0.55
        s = trimesh.creation.icosphere(3, radius=r)
        meshes.append(GlbMesh(f"node|{name}", np.asarray(s.vertices) + c - [0, 0, r * 0.75],
                              np.asarray(s.faces)))
    return meshes
