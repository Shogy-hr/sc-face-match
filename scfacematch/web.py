"""Local web app: a small JSON API + one static page (static/index.html).

Runs only on 127.0.0.1. Long tasks (head library, generating a character)
run as background jobs that the page polls.
"""
from __future__ import annotations

import base64
import io
import os
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, starbreaker
from .chf import ChfFile, ChfError
from .colors import hex_of, iris_color, to_game_eye_color
from .config import (LIBRARY_DIR, OUTPUT_DIR, active_channel, channels, custom_characters_dirs,
                     find_data_p4k, find_templates, game_root, load_config, normalize_root,
                     save_config, sc_roots)

STATIC = Path(__file__).parent / "static"
MALE_HASH = 0xDD6C67F6

PART_HR = {
    "EyebrowLeft": "Obrva lijevo", "EyebrowRight": "Obrva desno", "EyeLeft": "Oko lijevo",
    "EyeRight": "Oko desno", "Nose": "Nos", "EarLeft": "Uho lijevo", "EarRight": "Uho desno",
    "CheekLeft": "Obraz lijevo", "CheekRight": "Obraz desno", "Mouth": "Usta",
    "Jaw": "Čeljust", "Crown": "Čelo", "Neck": "Vrat",
}
# Groups shown as bars on the result screen
SCORE_GROUPS = [
    ("Profil (nos, brada, čelo)", ["Profile"]),
    ("Čeljust i brada", ["Jaw"]),
    ("Oči", ["EyeLeft", "EyeRight"]),
    ("Obrve", ["EyebrowLeft", "EyebrowRight"]),
    ("Nos", ["Nose"]),
    ("Usta", ["Mouth"]),
    ("Obrazi", ["CheekLeft", "CheekRight"]),
    ("Čelo", ["Crown"]),
]

app = FastAPI(title="SC Face Match")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ── helpers ─────────────────────────────────────────────────────────────────
def gender_of_chf(path) -> str | None:
    try:
        return "M" if ChfFile.load(path).dna.gender_hash == MALE_HASH else "F"
    except (ChfError, OSError):
        return None


def library_file(gender: str) -> Path:
    """Library for a gender in the current game version.

    Male is a known body hash; for female use the hash of any female character
    the player exported (there is no female library before one exists).
    """
    ch = active_channel()
    if gender == "M":
        return LIBRARY_DIR / f"heads_{ch}_{MALE_HASH:08x}.npz"
    for t in find_templates():
        try:
            h = ChfFile.load(t).dna.gender_hash
        except (ChfError, OSError):
            continue
        if h != MALE_HASH:
            return LIBRARY_DIR / f"heads_{ch}_{h:08x}.npz"
    for p in sorted(LIBRARY_DIR.glob(f"heads_{ch}_*.npz")):
        if not p.stem.endswith(f"{MALE_HASH:08x}"):
            return p
    return LIBRARY_DIR / f"heads_{ch}_female.npz"


def library_info(gender: str) -> dict:
    from .heads import Library
    p = library_file(gender)
    if not p.exists():
        return {"ready": False}
    try:
        lib = Library.load(p)
    except Exception:
        return {"ready": False, "broken": True}
    return {"ready": True, "heads": len(lib.head_ids), "built": lib.meta.get("built"),
            "angles": (lib.views is not None and lib.profiles is not None
                       and bool(lib.meta.get("profile_frame")))}


def templates(gender: str | None = None) -> list[dict]:
    """Characters exported from the game; ones this tool made are listed last."""
    import re
    made = {p.name for p in OUTPUT_DIR.glob("*.chf")} if OUTPUT_DIR.exists() else set()
    out = []
    for p in find_templates():
        g = gender_of_chf(p)
        if g is None or (gender and g != gender):
            continue
        gen = p.name in made or bool(re.search(r"_\d{8}_\d{6}$", p.stem))
        out.append({"path": str(p), "name": p.stem, "gender": g, "generated": gen,
                    "modified": time.strftime("%d.%m.%Y", time.localtime(p.stat().st_mtime))})
    out.sort(key=lambda t: t["generated"])   # stable: keeps newest-first within groups
    return out


def img_url(rgb: np.ndarray, max_side=720, quality=82) -> str:
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(rgb[..., :3]))
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ── jobs ────────────────────────────────────────────────────────────────────
JOBS: dict[str, dict] = {}
BUSY = {"n": 0}


def start_job(kind: str, fn, *args) -> str:
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "kind": kind, "state": "running", "log": [], "progress": None,
           "result": None, "error": None}
    JOBS[jid] = job

    def log(msg):
        job["log"].append(str(msg))

    def run():
        BUSY["n"] += 1
        try:
            job["result"] = fn(job, log, *args)
            job["state"] = "done"
        except Exception as e:
            job["error"] = str(e)
            job["state"] = "error"
            log("GREŠKA: " + str(e))
            log(traceback.format_exc())
        finally:
            BUSY["n"] -= 1

    threading.Thread(target=run, daemon=True).start()
    return jid


@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "Nepoznat posao")
    return {k: job[k] for k in ("id", "kind", "state", "progress", "result", "error")} | \
        {"log": job["log"][-200:]}


def _build_library_job(job, log, gender: str, template: str | None, force: bool):
    from .heads import build_library
    if not starbreaker.find_exe():
        log("Preuzimam StarBreaker ...")
        starbreaker.download_latest(log=log)
    tpl = template or next((t["path"] for t in templates(gender)), None)
    if not tpl:
        raise RuntimeError(("Muški" if gender == "M" else "Ženski") +
                           " lik nije pronađen. U igri napravi i izvezi lika tog spola.")
    job["progress"] = {"done": 0, "total": 61}

    def prog(h):
        job["progress"] = {"done": h + 1, "total": max(61, h + 1)}

    path = build_library(Path(tpl), log=log, progress=prog, force=force)
    return {"library": path.name, "info": library_info(gender)}


# ── status & settings ───────────────────────────────────────────────────────
@app.get("/api/status")
def status():
    root = game_root()
    exe = starbreaker.find_exe()
    cc = custom_characters_dirs()
    return {
        "game": {"root": str(root) if root else None, "channel": active_channel(),
                 "channels": channels(root), "roots": [str(r) for r in sc_roots()],
                 "p4k": str(find_data_p4k() or "") or None,
                 "characters": str(cc[0]) if cc else None},
        "starbreaker": str(exe) if exe else None,
        "libraries": {"M": library_info("M"), "F": library_info("F")},
        "templates": templates(),
        "busy": BUSY["n"] > 0,
    }


class GameSettings(BaseModel):
    root: str | None = None
    channel: str | None = None


@app.post("/api/settings/game")
def set_game(s: GameSettings):
    cfg = load_config()
    if s.root is not None:
        r = normalize_root(s.root) if s.root else None
        if s.root and r is None:
            raise HTTPException(400, "U toj mapi nema Star Citizena. Odaberi mapu "
                                     "…\\Roberts Space Industries\\StarCitizen.")
        cfg["sc_root"] = str(r) if r else ""
        cfg["data_p4k"] = cfg["custom_characters_dir"] = ""
    if s.channel:
        cfg["channel"] = s.channel
    save_config(cfg)
    return status()


@app.post("/api/starbreaker/download")
def sb_download():
    return {"job": start_job("starbreaker", lambda job, log: str(starbreaker.download_latest(log=log)))}


class BuildReq(BaseModel):
    gender: str
    template: str | None = None
    force: bool = False


@app.post("/api/library/build")
def build(req: BuildReq):
    return {"job": start_job("library", _build_library_job, req.gender, req.template, req.force)}


# ── photos ──────────────────────────────────────────────────────────────────
SESSIONS: dict[str, dict] = {}


@app.post("/api/analyze")
async def analyze(gender: str = "M", left: UploadFile | None = File(None),
                  front: UploadFile | None = File(None), right: UploadFile | None = File(None),
                  profile: UploadFile | None = File(None)):
    from . import geometry as g
    from .landmarks import NoFaceFound, draw_landmarks, load_image
    from .pipeline import landmarker
    slots = {"left": left, "front": front, "right": right}
    sid = uuid.uuid4().hex[:10]
    sess = {"gender": gender, "photos": {}, "lms": {}, "iris": {}, "profile": None}
    out = {}
    if profile is not None:
        out["profile"] = await _analyze_profile(profile, gender, sess)
    for key, f in slots.items():
        if f is None:
            continue
        try:
            rgb = load_image(io.BytesIO(await f.read()))
        except Exception:
            out[key] = {"found": False, "message": "Ovo nije slika koju mogu otvoriti."}
            continue
        try:
            pts = landmarker().detect(rgb)
        except NoFaceFound:
            out[key] = {"found": False, "message": "Lice nije pronađeno. Probaj jasniju sliku "
                                                    "s cijelim licem i dobrim svjetlom.",
                        "image": img_url(rgb)}
            continue
        sess["photos"][key] = rgb
        sess["lms"][key] = pts
        sess["iris"][key] = landmarker().last_iris
        out[key] = {"found": True, "image": img_url(draw_landmarks(rgb, pts))}
    if not sess["lms"]:
        raise HTTPException(400, "Ni na jednoj slici nije pronađeno lice.")
    # angles: against the library when there is one, else relative to the front
    from .views import MAX_USABLE_YAW
    angles = _angles(sess, gender)
    for key, a in angles.items():
        out[key]["angle"] = round(a)
        if abs(a) >= MAX_USABLE_YAW:
            out[key]["usable"] = False
            out[key]["message"] = ("Skoro čisti profil - ova slika se neće koristiti. "
                                   "Okreni glavu oko 30°.")
    # eye colour from the most frontal photo
    keys = list(sess["lms"])
    fk = min(keys, key=lambda k: g._asymmetry(g.normalize(sess["lms"][k])))
    eye = iris_color(sess["photos"][fk], sess["iris"][fk])
    eye_info = {"photo": hex_of(eye), "game": hex_of(to_game_eye_color(eye))} if eye else None
    tips = []
    if len(keys) == 1:
        tips.append("S tri slike (lijevo, sprijeda, desno) rezultat je puno točniji.")
    if angles and len(keys) > 1 and max(abs(a) for a in angles.values()) < 10:
        tips.append("Sve slike su gotovo ravno. Za bočne slike okreni glavu oko 30°.")
    usable = [k for k, a in angles.items() if abs(a) < MAX_USABLE_YAW]
    if not usable:
        tips.append("Sve slike su skoro čisti profil. Dodaj sliku sprijeda.")
    SESSIONS[sid] = sess
    return {"session": sid, "photos": out, "eye": eye_info, "tips": tips}


def _angles(sess, gender) -> dict:
    from . import geometry as g
    lms = sess["lms"]
    lp = library_file(gender)
    if lp.exists():
        from .heads import Library
        from .views import AngleBank
        lib = Library.load(lp)
        if lib.views is not None:
            bank = AngleBank(lib.views, lib.view_yaws)
            return {k: bank.estimate_yaw(v[:, :2]) for k, v in lms.items()}
    ref_key = min(lms, key=lambda k: g._asymmetry(g.normalize(lms[k])))
    ref = g.normalize(lms[ref_key])
    return {k: g.yaw_of(g.normalize(v), ref) for k, v in lms.items()}


async def _analyze_profile(f: UploadFile, gender: str, sess: dict) -> dict:
    from .landmarks import load_image
    from .profile import NOT_PROFILE_COST, ProfileTerm, Segmenter, draw
    try:
        rgb = load_image(io.BytesIO(await f.read()))
    except Exception:
        return {"found": False, "message": "Ovo nije slika koju mogu otvoriti."}
    sess["profile"] = rgb
    lp = library_file(gender)
    if lp.exists():
        from .heads import Library
        lib = Library.load(lp)
        if lib.profiles is not None:
            term = ProfileTerm(lib.profiles, lib.head_ids)
            info = term.read(rgb, Segmenter())
            if not info.get("found"):
                return {"found": False, "image": img_url(rgb),
                        "message": "Obris lica nije pronađen. Treba čista pozadina iza glave."}
            ok = info["cost"] <= NOT_PROFILE_COST
            return {"found": True, "usable": ok, "image": img_url(draw(rgb, info)),
                    "message": "Obris pronađen." if ok else
                    "Ovo ne izgleda kao profil. Glava treba biti okrenuta točno u stranu."}
    # no library with outlines yet: show the silhouette, check it when generating
    import cv2
    mask = Segmenter().mask(rgb).astype(np.uint8)
    over = rgb.copy()
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(over, cnts, -1, (63, 214, 208), max(2, rgb.shape[0] // 300))
    return {"found": True, "image": img_url(over),
            "message": "Obris će se usporediti s glavama pri izradi lika."}


class GenerateReq(BaseModel):
    session: str
    template: str
    name: str = "Moj lik"
    beard: bool = False
    eye: str = "auto"          # "auto", "off" or "#rrggbb"
    smooth: float = 0.05
    symmetric: bool = False
    swap_lr: bool = False
    preview: bool = True
    refine: bool = False       # experimental analysis-by-synthesis fine-tuning


def _generate_job(job, log, req: GenerateReq):
    from .heads import Library, build_library, render_chf_preview
    from .pipeline import match
    sess = SESSIONS.get(req.session)
    if not sess:
        raise RuntimeError("Slike više nisu u memoriji - učitaj ih ponovno.")
    gender = gender_of_chf(req.template)
    if gender is None:
        raise RuntimeError("Ne mogu pročitati odabrani lik.")
    lp = library_file(gender)
    outdated = False
    known = None                     # number of heads, if a library existed
    if lp.exists():
        try:
            _l = Library.load(lp)
            known = len(_l.head_ids)
            outdated = (_l.views is None or _l.profiles is None
                        or not _l.meta.get("profile_frame"))
        except Exception:
            outdated = True
    if not lp.exists() or outdated:
        if outdated:
            log("Glave su pripremljene starijom verzijom - pripremam ih ponovno za usporedbu "
                "(jednom, par minuta) ...")
        else:
            log("Prvi put za ovaj spol: pripremam glave iz igre (nekoliko minuta) ...")
        stage = "upgrade" if outdated else "library"
        job["progress"] = {"done": 0, "total": known, "stage": stage}

        def prog(h):
            job["progress"] = {"done": h + 1, "total": max(known, h + 1) if known else None,
                               "stage": stage}
        if not starbreaker.find_exe():
            starbreaker.download_latest(log=log)
        lp = build_library(Path(req.template), log=log, progress=prog)
    job["progress"] = {"stage": "fit"}
    lib = Library.load(lp)
    order = [k for k in ("left", "front", "right") if k in sess["photos"]]
    eye = req.eye
    if eye == "auto":
        eye_opt = True
    elif eye == "off":
        eye_opt = False
    else:
        h = eye.lstrip("#")
        eye_opt = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    model = None
    if req.refine:
        model = ensure_blend_model(Path(req.template), lib, job, log)
        job["progress"] = {"stage": "fit"}
    log("Tražim najbližu kombinaciju glava ...")

    def refine_prog(n, total, ratio):
        job["progress"] = {"stage": "refine", "done": n, "total": total,
                           "gain": round(100 * (1 - ratio))}
    res = match([sess["photos"][k] for k in order], Path(req.template), lib, name=req.name,
                regularization=req.smooth, symmetric=req.symmetric, swap_lr=req.swap_lr,
                mode="views", beard=req.beard, eye_color=eye_opt, blend_model=model,
                refine_evals=600 if model else 0, progress=refine_prog, log=log,
                profile_image=sess.get("profile"))
    fit = res.fit
    preview = []
    if req.preview:
        job["progress"] = {"stage": "preview"}
        log("Slažem lik kao u igri za pregled ...")
        try:
            preview = [img_url(x, 640) for x in render_chf_preview(res.chf_path, lib, yaws=(0.0, 30.0))]
        except Exception as e:
            res.warnings.append(f"Pregled nije uspio: {e}")
    groups = []
    if fit.part_scores:
        for label, parts in SCORE_GROUPS:
            vals = [fit.part_scores[p] for p in parts if p in fit.part_scores]
            if vals:
                groups.append({"label": label, "score": round(float(np.mean(vals)))})
    parts = [{"part": PART_HR.get(p, p),
              "heads": [{"head": h, "share": round(w * 100)} for h, w in
                        sorted(ws.items(), key=lambda t: -t[1])]}
             for p, ws in fit.parts.items()]
    front_key = "front" if "front" in sess["photos"] else order[0]
    return {
        "file": res.chf_path.name, "score": round(fit.score) if fit.score is not None else None,
        "groups": groups, "parts": parts, "angles": [round(a) for a in res.yaws],
        "eye": {"photo": hex_of(fit.eye_photo) if fit.eye_photo else None,
                "game": hex_of(fit.eye_game) if fit.eye_game else None},
        "preview": preview, "photo": img_url(sess["photos"][front_key], 640),
        "refine_gain": round(100 * fit.refine_gain) if fit.refine_gain is not None else None,
        "warnings": res.warnings,
    }


def ensure_blend_model(template: Path, lib, job, log):
    """Load the learned blend model, building it (StarBreaker exports) if needed."""
    from . import blendmodel
    from .heads import load_glb
    tpl = ChfFile.load(template)
    path = blendmodel.model_path(tpl)
    if path.exists():
        m = blendmodel.BlendModel.load(path)
        if m.head_ids == lib.head_ids:
            return m
    log("Jednom za ovaj spol: učim kako igra miješa dijelove lica (par minuta) ...")
    job["progress"] = {"stage": "blendmodel", "done": 0, "total": 1}

    def prog(done, total):
        job["progress"] = {"stage": "blendmodel", "done": done, "total": total}
    if not starbreaker.find_exe():
        starbreaker.download_latest(log=log)
    m = blendmodel.build(template, lib, lambda c: starbreaker.to_glb(c, c.with_suffix(".glb")),
                         load_glb, log=log, progress=prog)
    m.save(path)
    return m


@app.post("/api/generate")
def generate(req: GenerateReq):
    return {"job": start_job("generate", _generate_job, req)}


# ── characters ──────────────────────────────────────────────────────────────
@app.get("/api/characters")
def characters():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = custom_characters_dirs()
    installed = {p.name for p in dest[0].glob("*.chf")} if dest else set()
    out = []
    for p in sorted(OUTPUT_DIR.glob("*.chf"), key=os.path.getmtime, reverse=True):
        out.append({"file": p.name, "gender": gender_of_chf(p),
                    "made": time.strftime("%d.%m.%Y %H:%M", time.localtime(p.stat().st_mtime)),
                    "installed": p.name in installed})
    return {"characters": out, "game_folder": str(dest[0]) if dest else None}


def _out_file(name: str) -> Path:
    p = (OUTPUT_DIR / Path(name).name)
    if p.suffix != ".chf" or not p.exists():
        raise HTTPException(404, "Lik nije pronađen.")
    return p


@app.get("/api/characters/{name}/download")
def download(name: str):
    p = _out_file(name)
    return FileResponse(p, filename=p.name, media_type="application/octet-stream")


@app.post("/api/characters/{name}/install")
def install(name: str):
    p = _out_file(name)
    dest = custom_characters_dirs()
    if not dest:
        raise HTTPException(400, "Mapa s likovima igre nije pronađena. Provjeri mapu igre u Postavkama.")
    shutil.copy2(p, dest[0] / p.name)
    return {"installed": str(dest[0] / p.name)}


@app.delete("/api/characters/{name}")
def delete(name: str):
    _out_file(name).unlink()
    return {"ok": True}


# ── page + heartbeat ────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")


_last_ping = {"t": None, "bye": None}


@app.post("/api/ping")
def ping():
    _last_ping["t"] = time.time()
    return {"ok": True}


@app.post("/api/bye")
def bye():
    """Sent by the page when its tab closes (navigator.sendBeacon)."""
    _last_ping["bye"] = time.time()
    return {"ok": True}


def should_exit(now: float, busy: bool, bye_grace=4.0, idle=15.0) -> bool:
    """Quit soon after the last tab closed; never while a job is running.

    After a "bye" wait a few seconds: a reload or another open tab pings
    again within that time (tabs ping every 3 s) and cancels it.
    """
    if busy:
        return False
    t, b = _last_ping["t"], _last_ping["bye"]
    if b is not None and now - b > bye_grace and (t is None or t < b):
        return True
    return t is not None and now - t > idle


def _watchdog():
    while True:
        time.sleep(1)
        if should_exit(time.time(), BUSY["n"] > 0):
            os._exit(0)


def launch(port=7860, open_browser=True, auto_exit=False):
    import socket
    import sys
    import webbrowser

    import uvicorn
    url = f"http://127.0.0.1:{port}"
    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", port)) == 0:   # already running
            if open_browser:
                webbrowser.open(url)
            return
    if sys.stdout is None or sys.stderr is None or auto_exit:
        (config.ROOT / "logs").mkdir(exist_ok=True)
        f = open(config.ROOT / "logs" / "app.log", "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f
    if auto_exit:
        threading.Thread(target=_watchdog, daemon=True).start()
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
