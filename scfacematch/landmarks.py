"""Face landmark detection (MediaPipe Face Mesh topology, 468 points).

Uses the current MediaPipe Tasks API when available (the model is downloaded
once to ~/.scfacematch/), and falls back to the legacy `mp.solutions` API on
older MediaPipe builds that bundle the model.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
CACHE_DIR = Path(os.environ.get("SCFM_CACHE", Path.home() / ".scfacematch"))
N_POINTS = 468


class NoFaceFound(Exception):
    pass


class Landmarker:
    """detect(rgb uint8 HxWx3) -> (468, 3) float array in pixels (x, y, z*W).

    After a detection, `last_iris` holds the 10 iris points (centre + 4 ring
    points per eye) in pixels, or None if the model does not provide them.
    """

    last_iris: np.ndarray | None = None

    def __init__(self, model_path: str | None = None):
        self._impl = None
        try:
            import mediapipe as mp
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("mediapipe nije instaliran (pip install mediapipe)") from e
        self.mp = mp
        if hasattr(mp, "solutions") and model_path is None and \
                os.environ.get("SCFM_BACKEND") != "tasks":
            self._legacy = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1,
                refine_landmarks=True, min_detection_confidence=0.3)
            self._impl = "legacy"
            return
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        path = model_path or str(_ensure_model())
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=path),
            num_faces=1, min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3)
        self._tasks = vision.FaceLandmarker.create_from_options(opts)
        self._impl = "tasks"

    def detect(self, rgb: np.ndarray) -> np.ndarray:
        rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
        h, w = rgb.shape[:2]
        if self._impl == "legacy":
            res = self._legacy.process(rgb)
            if not res.multi_face_landmarks:
                raise NoFaceFound
            pts = res.multi_face_landmarks[0].landmark
        else:
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            res = self._tasks.detect(img)
            if not res.face_landmarks:
                raise NoFaceFound
            pts = res.face_landmarks[0]
        arr = np.array([[p.x * w, p.y * h, p.z * w] for p in pts[:N_POINTS]],
                       dtype=np.float64)
        self.last_iris = (np.array([[p.x * w, p.y * h] for p in pts[N_POINTS:N_POINTS + 10]])
                          if len(pts) >= N_POINTS + 10 else None)
        return arr


def _ensure_model() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / "face_landmarker.task"
    if not path.exists() or path.stat().st_size < 1_000_000:
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


def load_image(path_or_array) -> np.ndarray:
    """Load an image as RGB uint8, honour EXIF rotation, cap size at 1600px."""
    from PIL import Image, ImageOps
    if isinstance(path_or_array, np.ndarray):
        img = Image.fromarray(path_or_array)
    else:
        img = Image.open(path_or_array)
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = 1600 / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return np.asarray(img)


def draw_landmarks(rgb: np.ndarray, lm: np.ndarray) -> np.ndarray:
    import cv2
    out = rgb.copy()
    r = max(1, int(round(max(rgb.shape[:2]) / 400)))
    for x, y in lm[:, :2]:
        cv2.circle(out, (int(x), int(y)), r, (0, 255, 120), -1, cv2.LINE_AA)
    return out
