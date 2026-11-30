"""Tiny dependency-light mesh renderer (OpenCV painter's algorithm).

Good enough to show a shaded head to the face landmarker; no GPU needed.
Can also render a triangle-id buffer, used to find which mesh triangle a
detected landmark lies on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

SKIN = np.array([196, 150, 128], dtype=np.float64)
EYE_WHITE = np.array([235, 232, 228], dtype=np.float64)
IRIS = np.array([60, 45, 35], dtype=np.float64)
HAIR = np.array([74, 56, 42], dtype=np.float64)
BG = (70, 74, 80)


@dataclass
class Part:
    vertices: np.ndarray            # (N,3) world space
    faces: np.ndarray               # (F,3) int
    kind: str = "skin"              # skin | eye | dark
    name: str = ""
    colors: np.ndarray | None = None  # optional per-face RGB from the texture


@dataclass
class Camera:
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    forward: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))  # face looks along this
    # framing correction found on the first head: (dx, dy, scale), dx/dy in
    # units of the head radius along screen right/down
    frame: tuple = (0.0, 0.0, 1.0)


def basis(cam: Camera):
    up = np.asarray(cam.up, float)
    up = up / np.linalg.norm(up)
    fwd = np.asarray(cam.forward, float)
    fwd = fwd - up * (fwd @ up)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(up, fwd)  # viewer's right when looking at the face
    return right, up, fwd


def to_camera_frame(cam: Camera) -> np.ndarray:
    """Rows map world -> image-like axes (x right, y down, z away from viewer)."""
    right, up, fwd = basis(cam)
    return np.stack([right, -up, -fwd])


class View:
    """Projection of the scene for one head yaw."""

    def __init__(self, parts, cam, yaw_deg, size, center, radius, ss):
        allv = np.concatenate([p.vertices for p in parts])
        self.center = (allv.min(0) + allv.max(0)) / 2 if center is None else center
        self.radius = np.linalg.norm(allv - self.center, axis=1).max() if radius is None else radius
        a = np.radians(yaw_deg)
        rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        self.m = rot @ to_camera_frame(cam)
        self.face_dir = self.m @ basis(cam)[2]  # where the face looks, camera space
        self.right_world = basis(cam)[0]
        self.size, self.ss = size, ss
        self.big = size * ss
        self.dist = self.radius * 4.0
        self.f = self.big * 0.5 * self.dist / (self.radius * 1.15)

    def cam_space(self, v):
        c = (v - self.center) @ self.m.T
        c[:, 2] += self.dist
        return c

    def project(self, c):
        return c[:, :2] / c[:, 2:3] * self.f + self.big / 2


def basis_right(view: "View"):
    return view.right_world


def _triangles(parts, view: View):
    light = np.array([-0.35, -0.45, -1.0])
    light /= np.linalg.norm(light)
    out = []
    for pi, p in enumerate(parts):
        c = view.cam_space(p.vertices)
        tri = c[p.faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        centroid = tri.mean(1)
        # Winding is unknown, so light both sides: orient normals to the camera.
        facing = (n * centroid).sum(1)
        n = n * np.where(facing > 0, -1.0, 1.0)[:, None]
        shade = 0.28 + 0.72 * np.clip(n @ light, 0, 1)
        if p.colors is not None and p.kind != "eye":
            base = p.colors.astype(np.float64).copy()
        else:
            base = np.tile({"eye": EYE_WHITE, "dark": IRIS, "hair": HAIR}.get(p.kind, SKIN),
                           (len(tri), 1))
        if p.kind == "eye":
            # Paint the iris/pupil on the most forward-facing part of the eyeball
            # (eye textures are often missing or not plain albedo).
            # Paint the iris as a disc in the middle of each eye as seen from
            # the front. A part may hold one eye or both (split if there is a
            # clear gap between two clusters along the left-right axis).
            fd = view.face_dir
            sx = centroid @ (view.m @ view.right_world)
            order = np.sort(sx)
            gaps = np.diff(order)
            groups = [np.ones(len(sx), bool)]
            if len(gaps) and gaps.max() > 0.25 * (order[-1] - order[0]):
                cut = order[np.argmax(gaps)]
                groups = [sx <= cut, sx > cut]
            for sel in groups:
                pts = centroid[sel]
                lat = pts - np.outer(pts @ fd, fd)
                d = np.linalg.norm(lat - lat.mean(0), axis=1)
                idx = np.nonzero(sel)[0][d < 0.42 * d.max()]
                base[idx] = IRIS
        col = np.clip(base * shade[:, None], 0, 255)
        proj = view.project(c)[p.faces]
        out.append((pi, proj, centroid[:, 2], col))
    return out


def _draw(view: View, tris, ids: bool):
    big = view.big
    if ids:
        img = np.zeros((big, big, 3), np.uint8)
    else:
        img = np.empty((big, big, 3), np.uint8)
        img[:] = BG
    if not tris:
        return img, None
    proj = np.concatenate([t[1] for t in tris])
    depth = np.concatenate([t[2] for t in tris])
    col = np.concatenate([t[3] for t in tris])
    owner = np.concatenate([np.full(len(t[1]), t[0]) for t in tris])
    local = np.concatenate([np.arange(len(t[1])) for t in tris])
    order = np.argsort(-depth)
    shift = 4
    pts = np.round(proj * (1 << shift)).astype(np.int32)
    for i in order:
        if ids:
            k = int(i) + 1
            c = (k & 255, (k >> 8) & 255, (k >> 16) & 255)
        else:
            c = (int(col[i, 0]), int(col[i, 1]), int(col[i, 2]))
        cv2.fillConvexPoly(img, pts[i], c, lineType=cv2.LINE_8, shift=shift)
    return img, (owner, local, proj)


def render(parts: list[Part], cam: Camera, yaw_deg: float = 0.0,
           size: int = 640, center=None, radius=None, ss: int = 2) -> np.ndarray:
    """Render parts looking at the face, head turned by yaw."""
    view = View(parts, cam, yaw_deg, size, center, radius, ss)
    img, _ = _draw(view, _triangles(parts, view), ids=False)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def surface_points(parts: list[Part], cam: Camera, yaw_deg: float, pixels: np.ndarray,
                   size: int = 640, center=None, radius=None, ss: int = 2):
    """For image points (N,2) of a render, find the mesh surface under each.

    Returns a list of (part_index, vertex_ids[3], barycentric[3]) or None.
    """
    view = View(parts, cam, yaw_deg, size, center, radius, ss)
    idimg, info = _draw(view, _triangles(parts, view), ids=True)
    if info is None:
        return [None] * len(pixels)
    owner, local, proj = info
    idmap = idimg[..., 0].astype(np.int64) | (idimg[..., 1].astype(np.int64) << 8) | \
        (idimg[..., 2].astype(np.int64) << 16)
    out = []
    for x, y in pixels:
        bx, by = x * ss, y * ss
        xi, yi = int(np.floor(bx)), int(np.floor(by))
        k = 0
        for r in (0, 1, 2, 3, 5, 8, 12):
            win = idmap[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1]
            nz = win[win > 0]
            if nz.size:
                k = int(np.bincount(nz).argmax())
                break
        if k == 0:
            out.append(None)
            continue
        gi = k - 1
        pi, fi = int(owner[gi]), int(local[gi])
        a, b, c = proj[gi]
        out.append((pi, parts[pi].faces[fi].copy(), _barycentric(np.array([bx, by]), a, b, c)))
    return out


def _barycentric(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-12:
        return np.array([1 / 3, 1 / 3, 1 / 3])
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    bc = np.clip(np.array([1 - v - w, v, w]), 0, 1)
    return bc / bc.sum()
