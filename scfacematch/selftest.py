"""Accuracy self-test on the user's own machine.

Takes heads from the game (already exported into library/work), "photographs"
them at random angles that are not on the library grid, and checks how well
each matching mode finds them again:

* pure heads: one head on every face part - how many parts are recovered;
* blends (needs StarBreaker): random per-part mixes exported by the game's
  own blending - how often the dominant head of each part is found.

Prints a short report and writes it to logs/selftest.txt.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np

from .config import LIBRARY_DIR, ROOT, active_channel
from .chf import ChfFile, quantize
from .heads import Library, frame_of, head_parts, library_path, load_glb
from .landmarks import Landmarker, NoFaceFound
from .render import Camera, render


def _photos(meshes, lib, lm, rng):
    cam = Camera(np.array(lib.meta["up"], float), np.array(lib.meta["forward"], float),
                 tuple(lib.meta.get("frame", (0, 0, 1))))
    parts, dv = head_parts(meshes, lib.meta["dna_meshes"], lib.meta.get("exclude", ""))
    c, r = frame_of(dv, cam)
    yaws = [-rng.uniform(20, 50), rng.uniform(-6, 6), rng.uniform(20, 50)]
    out = []
    for y in yaws:
        shift = (np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 0]) * r * 0.05)
        img = render(parts, cam, y, size=820, center=c + shift, radius=r * rng.uniform(1.15, 1.4))
        try:
            out.append(lm.detect(img))
        except NoFaceFound:
            pass
    return out, yaws


_MODEL = {}


def _fit(mode, lms, lib, part_names):
    if mode == "refine":
        from .refine import Evaluator, candidates_for, refine
        from .views import AngleBank, fit_views
        bank = AngleBank(lib.views, lib.view_yaws)
        p2 = [x[:, :2] for x in lms]
        res, yaws = fit_views(p2, bank, lib.head_ids, part_names)
        ev = Evaluator(_MODEL["m"], lib, p2, yaws, _MODEL["lm"])
        res.parts, _, _ = refine(ev, res.parts, candidates_for(lib, p2, yaws, res.parts),
                                 max_evals=300, log=lambda *_: None)
        return res
    from . import geometry as g
    from .fit import fit
    from .views import AngleBank, fit_views
    if mode == "views":
        res, _ = fit_views([x[:, :2] for x in lms], AngleBank(lib.views, lib.view_yaws),
                           lib.head_ids, part_names)
        return res
    return fit(g.fuse_views(lms), lib.det, lib.head_ids, part_names)


def run(template: Path, n_pure=8, n_blend=4, seed=1, log=print, refine=False) -> str:
    from .starbreaker import StarBreakerError, find_exe, to_glb
    rng = random.Random(seed)
    tpl = ChfFile.load(template)
    lib = Library.load(library_path(tpl))
    if lib.views is None:
        raise RuntimeError("Knjižnica je stara - pripremi glave ponovno pa pokreni provjeru.")
    work = LIBRARY_DIR / "work" / active_channel() / f"{tpl.dna.gender_hash:08x}"
    lm = Landmarker()
    parts = tpl.dna.part_names
    if refine:
        from . import blendmodel
        from .web import ensure_blend_model
        _MODEL["m"] = ensure_blend_model(template, lib, {}, log)
        _MODEL["lm"] = lm
        log(f"Model miješanja: odstupanje od igre {_MODEL['m'].blend_check:.0%}")
    modes = ["views", "det"] + (["refine"] if refine else [])
    pure = {m: [] for m in modes}
    best = {m: 0 for m in modes}
    t0 = time.time()

    ids = [h for h in lib.head_ids if (work / f"head_{h:03d}.glb").exists()]
    for h in rng.sample(ids, min(n_pure, len(ids))):
        lms, _ = _photos(load_glb(work / f"head_{h:03d}.glb"), lib, lm, rng)
        if len(lms) < 2:
            continue
        for m in [x for x in modes if x != "refine"]:
            r = _fit(m, lms, lib, parts)
            tops = [max(w, key=w.get) for w in r.parts.values()]
            pure[m].append(sum(t == h for t in tops) / len(tops))
            best[m] += r.best_single_head == h
        log(f"  čista glava {h}: views {pure['views'][-1]:.0%}, det {pure['det'][-1]:.0%}")
    pure.pop("refine", None)

    blend = {m: [] for m in modes}
    if n_blend and find_exe():
        tmp = ROOT / "logs" / "selftest"
        tmp.mkdir(parents=True, exist_ok=True)
        for i in range(n_blend):
            c = ChfFile.from_bytes(tpl.to_bytes())
            truth = {}
            for p in parts:
                hs = rng.sample(lib.head_ids, 2)
                a = rng.uniform(0.6, 0.85)
                c.set_part(p, quantize({hs[0]: a, hs[1]: 1 - a}))
                truth[p] = hs[0]
            chf = tmp / f"blend_{i}.chf"
            c.save(chf)
            try:
                glb = to_glb(chf, chf.with_suffix(".glb"))
            except StarBreakerError as e:
                log(f"  mješavina {i}: StarBreaker nije uspio ({e})")
                continue
            lms, _ = _photos(load_glb(glb), lib, lm, rng)
            if len(lms) < 2:
                continue
            for m in modes:
                r = _fit(m, lms, lib, parts)
                hit = [max(r.parts[p], key=r.parts[p].get) == truth[p] for p in parts if p in r.parts]
                blend[m].append(float(np.mean(hit)))
            log(f"  mješavina {i}: " + ", ".join(f"{m} {blend[m][-1]:.0%}" for m in modes))

    lines = ["", "REZULTAT PROVJERE TOČNOSTI",
             f"glava u knjižnici: {len(lib.head_ids)}, trajanje {time.time() - t0:.0f} s"]
    for m in modes:
        head = (f"čiste glave: {np.mean(pure[m]):.0%} dijelova točno, najbliža glava točna "
                f"{best[m]}/{len(pure[m])}; ") if m in pure and pure[m] else ""
        lines.append(f"  {m:6s} {head}"
                     + (f"mješavine: {np.mean(blend[m]):.0%} glavnih glava točno" if blend[m] else ""))
    report = "\n".join(lines)
    log(report)
    out = ROOT / "logs" / "selftest.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report, encoding="utf-8")
    return report
