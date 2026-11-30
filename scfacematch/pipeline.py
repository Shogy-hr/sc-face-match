"""Photos -> fitted DNA -> .chf"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import calib
from . import geometry as g
from .chf import ChfFile, quantize
from .config import OUTPUT_DIR
from .fit import FitResult, fit
from .heads import Library
from .landmarks import Landmarker, NoFaceFound, draw_landmarks, load_image


@dataclass
class MatchResult:
    chf_path: Path
    fit: FitResult
    overlays: list[np.ndarray]
    yaws: list[float]
    warnings: list[str]


_LM: Landmarker | None = None


def landmarker() -> Landmarker:
    global _LM
    if _LM is None:
        _LM = Landmarker()
    return _LM


def photo_landmarks(images, warnings: list[str]):
    lms, overlays, used, irises, rgbs = [], [], [], [], []
    for i, im in enumerate(images):
        if im is None:
            continue
        rgb = load_image(im)
        try:
            pts = landmarker().detect(rgb)
        except NoFaceFound:
            warnings.append(f"Na slici {i + 1} nije pronađeno lice - preskočena.")
            continue
        lms.append(pts)
        irises.append(landmarker().last_iris)
        rgbs.append(rgb)
        overlays.append(draw_landmarks(rgb, pts))
        used.append(i)
    if not lms:
        raise NoFaceFound("Ni na jednoj slici nije pronađeno lice.")
    return lms, overlays, used, irises, rgbs


def match(images, template_path: Path, lib: Library, name: str = "",
          regularization: float = 0.05, symmetric: bool = False,
          swap_lr: bool = False, mode: str = "views", beard: bool = False,
          eye_color: bool = True, blend_model=None, refine_evals: int = 0,
          progress=None, log=print, profile_image=None) -> MatchResult:
    warnings: list[str] = []
    lms, overlays, used, irises, rgbs = photo_landmarks(images, warnings)
    fused = g.fuse_views(lms)
    ref = g.normalize(lms[int(np.argmin([g._asymmetry(g.normalize(x)) for x in lms]))])
    yaws = [g.yaw_of(g.normalize(x), ref) for x in lms]
    if len(lms) > 1 and max(abs(y) for y in yaws) < 8:
        warnings.append("Slike su gotovo iste - za bolji rezultat okreni glavu ~30° lijevo i desno.")

    template = ChfFile.load(template_path)
    if lib.meta.get("gender_hash") != f"{template.dna.gender_hash:08x}":
        raise ValueError("Predložak i knjižnica glava nisu istog spola/modela. "
                         "Izgradi knjižnicu s ovim predloškom.")
    if mode == "views" and lib.views is None:
        warnings.append("Knjižnica je stara - za bolji rezultat izgradi je ponovno "
                        "(brzo je, glave su već izvezene). Sad koristim način 'det'.")
        mode = "det"
    if mode == "views":
        from .views import MAX_USABLE_YAW, AngleBank, fit_views
        bank = AngleBank(lib.views, lib.view_yaws)
        est = [bank.estimate_yaw(x[:, :2]) for x in lms]
        keep = [i for i, y in enumerate(est) if abs(y) < MAX_USABLE_YAW]
        if not keep:
            raise NoFaceFound("Sve slike su skoro čisti profil. Treba barem jedna slika "
                              "sprijeda (najbolje i dvije okrenute oko 30°).")
        if len(keep) < len(lms):
            warnings.append(f"{len(lms) - len(keep)} slika je skoro čisti profil i nije korištena "
                            "(na profilu detektor izmišlja skrivenu polovicu lica). "
                            "Za bočne slike okreni glavu oko 30°.")
            lms = [lms[i] for i in keep]
            irises = [irises[i] for i in keep]
            rgbs = [rgbs[i] for i in keep]
        prof = _profile_term(lib, profile_image, beard, warnings)
        res, yaws = fit_views([x[:, :2] for x in lms], bank,
                              lib.head_ids, template.dna.part_names,
                              regularization=regularization, swap_lr=swap_lr,
                              symmetric=symmetric, beard=beard, profile=prof)
        if blend_model is not None and refine_evals > 0:
            _refine(res, blend_model, lib, [x[:, :2] for x in lms], yaws, beard, symmetric,
                    refine_evals, progress, log, warnings, profile=prof)
        _apply_eye_color(template, lms, irises, rgbs, eye_color, res, warnings)
        return _finish(res, template, name, overlays, yaws, warnings)
    if mode == "geo" and not lib.meta.get("geo_available", True):
        warnings.append("Knjižnica nema točnu geometriju - koristim zadani način (det).")
        mode = "det"
    if mode == "geo":
        # experimental: correct the landmarker's average-face bias using the
        # library's seen-vs-true landmarks, then fit true mesh geometry
        target, heads = calib.apply(lib.cal, fused), lib.geo
    else:
        # default: compare what the landmarker sees on the photo with what it
        # sees on each head render - same detector, same biases on both sides
        target, heads = fused, lib.det
    res = fit(target, heads, lib.head_ids, template.dna.part_names,
              regularization=regularization, swap_lr=swap_lr, symmetric=symmetric)
    _apply_eye_color(template, lms, irises, rgbs, eye_color, res, warnings)
    return _finish(res, template, name, overlays, yaws, warnings)


def _profile_term(lib, image, beard, warnings):
    """Read the side-profile photo against the library outlines (or None)."""
    if image is None:
        return None
    if lib.profiles is None:
        warnings.append("Glave nemaju obrise za profil - pripremi ih ponovno da se profil koristi.")
        return None
    from .landmarks import load_image
    from .profile import NOT_PROFILE_COST, ProfileTerm
    term = ProfileTerm(lib.profiles, lib.head_ids, beard=beard)
    info = term.read(load_image(image))
    if not info.get("found"):
        warnings.append("Na profilnoj slici nisam našao obris lica - profil nije korišten.")
        return None
    if info["cost"] > NOT_PROFILE_COST:
        warnings.append("Profilna slika ne izgleda kao profil (glava okrenuta 90°) - nije korištena.")
        return None
    return term


def _refine(res, model, lib, photos2d, yaws, beard, symmetric, max_evals, progress, log,
            warnings, profile=None):
    """Analysis-by-synthesis fine-tuning; replaces weights and scores if it helps."""
    from .refine import Evaluator, candidates_for, refine
    if model.blend_check > 0.4:
        warnings.append(f"Model miješanja odstupa od igre {model.blend_check:.0%} - "
                        "fino podešavanje preskočeno.")
        return
    known = set(model.head_ids)
    if any(h not in known for w in res.parts.values() for h in w):
        warnings.append("Model miješanja ne odgovara knjižnici - pripremi glave ponovno.")
        return
    ev = Evaluator(model, lib, photos2d, yaws, landmarker(), beard=beard, profile=profile)
    cands = candidates_for(lib, photos2d, yaws, res.parts)
    best, e0, e1 = refine(ev, res.parts, cands, max_evals=max_evals, symmetric=symmetric,
                          progress=progress, log=log)
    res.parts = best
    res.refine_gain = float(1 - e1 / e0) if np.isfinite(e0) and e0 > 0 else 0.0
    # likeness measured on the actual blended head vs an even mix of all heads
    _, reg_fit = ev.error(best, per_region=True)
    even = {p: {h: 1.0 for h in model.head_ids} for p in best}
    _, reg_avg = ev.error(even, per_region=True)
    if reg_fit and reg_avg:
        scores = {p: float(np.clip(50 + 50 * (1 - reg_fit[p] / max(reg_avg[p], 1e-9)), 0, 100))
                  for p in reg_fit}
        lw = g.landmark_weights(beard)
        wts = {p: float(np.mean(lw[g.REGIONS[p]])) * len(g.REGIONS[p]) for p in scores}
        res.part_scores = scores
        res.score = sum(scores[p] * wts[p] for p in scores) / sum(wts.values())


def _apply_eye_color(template, lms, irises, rgbs, enabled, res, warnings):
    """Measure the iris on the most frontal photo and write EyeColor."""
    from .chf import EYE_COLOR, SLOT_EYES
    from .colors import iris_color, to_game_eye_color
    res.eye_photo = res.eye_game = None
    if isinstance(enabled, (tuple, list)):          # colour chosen by the user
        res.eye_game = tuple(int(v) for v in enabled[:3])
        if not template.set_color(SLOT_EYES, EYE_COLOR, res.eye_game):
            warnings.append("Predložak nema postavljenu boju očiju - odaberi je u igri.")
            res.eye_game = None
        return
    front = int(np.argmin([g._asymmetry(g.normalize(x)) for x in lms]))
    photo = iris_color(rgbs[front], irises[front])
    if photo is None:
        return
    res.eye_photo = photo
    res.eye_game = to_game_eye_color(photo)
    if not enabled:
        return
    if not template.set_color(SLOT_EYES, EYE_COLOR, res.eye_game):
        warnings.append("Predložak nema postavljenu boju očiju - u igri je odaberi ručno "
                        "(ili u predlošku promijeni boju očiju, izvezi ga i probaj ponovno).")
        res.eye_game = None


def _finish(res, template, name, overlays, yaws, warnings) -> MatchResult:
    for part, w in res.parts.items():
        template.set_part(part, quantize(w))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c for c in name if c.isalnum() or c in "-_ ").strip() or "face_match"
    out = OUTPUT_DIR / f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}.chf"
    template.save(out)
    return MatchResult(out, res, overlays, yaws, warnings)
