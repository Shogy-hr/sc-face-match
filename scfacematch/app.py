"""Web UI (runs locally, opens in your browser)."""
from __future__ import annotations

import queue
import shutil
import threading
import traceback
from pathlib import Path

import gradio as gr

from . import starbreaker
from .chf import ChfFile, ChfError
from .config import (LIBRARY_DIR, custom_characters_dirs, find_templates, load_config,
                     save_config)
from .heads import Library, build_library, library_path, render_chf_preview

PART_HR = {
    "EyebrowLeft": "Obrva L", "EyebrowRight": "Obrva D", "EyeLeft": "Oko L",
    "EyeRight": "Oko D", "Nose": "Nos", "EarLeft": "Uho L", "EarRight": "Uho D",
    "CheekLeft": "Obraz L", "CheekRight": "Obraz D", "Mouth": "Usta",
    "Jaw": "Čeljust", "Crown": "Čelo/tjeme", "Neck": "Vrat",
}


# ── helpers ─────────────────────────────────────────────────────────────────
MALE_HASH = 0xDD6C67F6   # gender hash of the male body in 4.x characters


def gender_of(path) -> str:
    try:
        return "M" if ChfFile.load(path).dna.gender_hash == MALE_HASH else "Ž"
    except Exception:
        return "?"


def _template_choices():
    """(label, path) pairs: 'Ž | lik.chf' so the gender is visible."""
    return [(f"{gender_of(p)} | {p.name}", str(p)) for p in find_templates()]


def _resolve_template(choice, upload):
    path = upload if upload else choice
    if not path:
        raise gr.Error("Odaberi ili učitaj svoj .chf lik (predložak).")
    path = Path(path)
    try:
        ChfFile.load(path)
    except (ChfError, OSError) as e:
        raise gr.Error(f"Ne mogu pročitati {path.name}: {e}")
    return path


def _status_md():
    from .config import active_channel, find_data_p4k, game_root
    exe = starbreaker.find_exe()
    dirs = custom_characters_dirs()
    temps = find_templates()
    ch = active_channel()
    libs = sorted(LIBRARY_DIR.glob(f"heads_{ch}_*.npz"))
    root, p4k = game_root(), find_data_p4k()
    lines = [
        f"- **Igra:** {'✅ ' + str(root) + ' → **' + ch + '**' if root else '❌ nije pronađena - odaberi mapu igre ispod'}",
        f"- **Data.p4k:** {'✅ ' + str(p4k) if p4k else '❌ nije pronađen za ' + ch}",
        f"- **StarBreaker:** {'✅ ' + str(exe) if exe else '❌ nije pronađen - klikni *Preuzmi StarBreaker*'}",
        f"- **Likovi:** {'✅ ' + str(dirs[0]) if dirs else '⚠️ mapa CustomCharacters nije pronađena (možeš učitati .chf ručno)'}",
        f"- **Izvezeni likovi (predlošci):** {len(temps)}",
    ]
    for lp in libs:
        try:
            lib = Library.load(lp)
            sex = "muške" if lp.stem.endswith(f"{MALE_HASH:08x}") else "ženske"
            lines.append(f"- **Knjižnica glava ({ch}, {sex}):** ✅ {len(lib.head_ids)} glava, "
                         f"izgrađena {lib.meta.get('built', '?')}"
                         + ("" if lib.views is not None else
                            " - ⚠️ stara verzija, izgradi ponovno za način 'views' (brzo)"))
        except Exception:
            lines.append(f"- **Knjižnica glava ({ch}):** ⚠️ {lp.name} je oštećena, izgradi ponovno")
    if not libs:
        lines.append(f"- **Knjižnica glava ({ch}):** ❌ još nije izgrađena")
    have = {("M" if lp.stem.endswith(f"{MALE_HASH:08x}") else "Ž") for lp in libs}
    for sx, word in (("M", "muške"), ("Ž", "ženske")):
        if sx not in have and libs:
            lines.append(f"- Za {word} likove izgradi zasebnu knjižnicu s {word[:-1]}im "
                         "predloškom.")
    return "\n".join(lines)


# ── actions ─────────────────────────────────────────────────────────────────
def do_download():
    try:
        exe = starbreaker.download_latest()
        gr.Info(f"StarBreaker spreman: {exe.name}")
    except Exception as e:
        raise gr.Error(str(e))
    return _status_md()


def _root_choices():
    from .config import game_root, sc_roots
    roots = [str(r) for r in sc_roots()]
    cur = game_root()
    if cur and str(cur) not in roots:
        roots.insert(0, str(cur))
    return roots


def do_root_changed(root):
    from .config import channels, normalize_root
    have = channels(normalize_root(root))
    if not have:
        return gr.update(choices=[], value=None)
    cur = load_config().get("channel")
    return gr.update(choices=have, value=cur if cur in have else have[0])


def do_save_game(root, channel):
    from .config import normalize_root
    r = normalize_root(root)
    if root and r is None:
        raise gr.Error("U toj mapi nema Star Citizena (tražim LIVE\\Data.p4k ili PTU\\Data.p4k). "
                       "Odaberi mapu ...\\Roberts Space Industries\\StarCitizen.")
    cfg = load_config()
    cfg["sc_root"] = str(r) if r else ""
    cfg["channel"] = channel or "LIVE"
    # explicit game choice replaces old manual paths
    cfg["data_p4k"] = ""
    cfg["custom_characters_dir"] = ""
    save_config(cfg)
    gr.Info(f"Koristim {cfg['channel']} iz {r or 'automatski pronađene mape'}.")
    t = _template_choices()
    return (_status_md(), gr.update(choices=t, value=t[0][1] if t else None),
            gr.update(choices=t, value=t[0][1] if t else None))


def do_save_settings(p4k, cc_dir, sb_exe):
    cfg = load_config()
    cfg["data_p4k"] = p4k.strip()
    cfg["custom_characters_dir"] = cc_dir.strip()
    cfg["starbreaker_exe"] = sb_exe.strip()
    save_config(cfg)
    gr.Info("Postavke spremljene.")
    return _status_md(), gr.update(choices=_template_choices())


def do_build(choice, upload, force, debug):
    template = _resolve_template(choice, upload)
    q: queue.Queue = queue.Queue()
    result = {}

    def work():
        try:
            result["path"] = build_library(template, log=q.put, force=force, debug=debug)
        except Exception as e:
            result["error"] = e
            q.put("GREŠKA: " + str(e))
            q.put(traceback.format_exc())
        finally:
            _BUSY["n"] -= 1
            q.put(None)

    _BUSY["n"] += 1
    threading.Thread(target=work, daemon=True).start()
    log = ""
    while True:
        msg = q.get()
        if msg is None:
            break
        log += msg + "\n"
        yield log, gr.update()
    yield log, _status_md()


def do_match(left, front, right, choice, upload, name, reg, symmetric, swap_lr, mode,
             want_preview, beard="Ne", eye_color=True):
    from .pipeline import match
    template = _resolve_template(choice, upload)
    lp = library_path(ChfFile.load(template))
    if not lp.exists():
        sex = "muški" if gender_of(template) == "M" else "ženski"
        raise gr.Error(f"Predložak je {sex} lik, a za taj spol još nema knjižnice glava. "
                       f"U kartici 1 odaberi {sex} ćelavi predložak i izgradi knjižnicu.")
    lib = Library.load(lp)
    imgs = [left, front, right]
    if all(i is None for i in imgs):
        raise gr.Error("Učitaj barem jednu fotografiju (najbolje sve tri).")
    try:
        res = match(imgs, template, lib, name=name, regularization=reg,
                    symmetric=symmetric, swap_lr=swap_lr, mode=mode,
                    beard=(beard == "Da"), eye_color=eye_color)
    except Exception as e:
        raise gr.Error(str(e))

    md = [f"### Gotovo: `{res.chf_path.name}`",
          f"Blend je **{res.fit.improvement:.0f}% bliže** tvom licu od najbliže pojedinačne glave "
          f"(glava {res.fit.best_single_head}).",
          "Procijenjeni kutovi slika: " + ", ".join(f"{y:+.0f}°" for y in res.yaws), ""]
    from .colors import hex_of
    if res.fit.eye_game:
        md.append(f"**Boja očiju:** na slici {hex_of(res.fit.eye_photo)} → u liku "
                  f"{hex_of(res.fit.eye_game)}")
    elif res.fit.eye_photo:
        md.append(f"**Boja očiju na slici:** {hex_of(res.fit.eye_photo)} (nije upisana)")
    for w in res.warnings:
        md.append(f"⚠️ {w}")
    md += ["", "| Dio lica | Glave (udio) |", "|---|---|"]
    for part, w in res.fit.parts.items():
        md.append(f"| {PART_HR.get(part, part)} | " + ", ".join(
            f"#{h} {x * 100:.0f}%" for h, x in sorted(w.items(), key=lambda t: -t[1])) + " |")
    used = {}
    for w in res.fit.parts.values():
        for h, x in w.items():
            used[h] = used.get(h, 0) + x
    top = sorted(used, key=lambda h: -used[h])[:8]
    heads_gallery = [(lib.thumb(h), f"glava #{h}") for h in top]

    preview = []
    if want_preview:
        try:
            preview = [(img, cap) for img, cap in zip(render_chf_preview(res.chf_path, lib),
                                                      ["sprijeda", "poluprofil"])]
        except Exception as e:
            md.append(f"\n(Pregled nije uspio: {e})")
    return ("\n".join(md), res.overlays, preview, heads_gallery, str(res.chf_path),
            str(res.chf_path))


def do_install(chf_path):
    if not chf_path:
        raise gr.Error("Prvo napravi lik.")
    dirs = custom_characters_dirs()
    if not dirs:
        raise gr.Error("Mapa CustomCharacters nije pronađena. Upiši je u Postavkama ili "
                       "ručno kopiraj .chf datoteku.")
    dest = dirs[0] / Path(chf_path).name
    shutil.copy2(chf_path, dest)
    gr.Info(f"Kopirano u {dest}")
    return f"✅ Kopirano u `{dest}` - u igri otvori character creator i učitaj lik."


# ── layout ──────────────────────────────────────────────────────────────────
def build_ui():
    cfg = load_config()
    temps = _template_choices()
    with gr.Blocks(title="SC Face Match") as ui:
        gr.Markdown("# SC Face Match\nIz 1-3 fotografije složi najbliže lice u Star Citizen "
                    "DNA sustavu i spremi ga kao .chf lik.")
        with gr.Tab("1. Postavljanje"):
            status = gr.Markdown(_status_md())
            with gr.Row():
                dl = gr.Button("Preuzmi StarBreaker")
                refresh = gr.Button("Osvježi status")
            gr.Markdown("### Igra")
            from .config import active_channel, channels, game_root
            _root = game_root()
            _chs = channels(_root)
            with gr.Row():
                root_dd = gr.Dropdown(_root_choices(), value=str(_root) if _root else None,
                                      allow_custom_value=True, scale=4,
                                      label="Mapa igre (...\\Roberts Space Industries\\StarCitizen) - "
                                            "odaberi ili zalijepi putanju")
                chan_dd = gr.Dropdown(_chs, value=active_channel() if _chs else None,
                                      label="Verzija", scale=1)
            save_game = gr.Button("Koristi ovu igru")
            with gr.Accordion("Napredne postavke (obično ne treba dirati)", open=False):
                p4k = gr.Textbox(cfg["data_p4k"], label="Data.p4k (prazno = iz mape igre)")
                ccd = gr.Textbox(cfg["custom_characters_dir"],
                                 label="Mapa CustomCharacters (prazno = iz mape igre)")
                sbe = gr.Textbox(cfg["starbreaker_exe"], label="starbreaker.exe (prazno = automatski)")
                save = gr.Button("Spremi postavke")
            gr.Markdown(
                "### Knjižnica glava\n"
                "1. U igri napravi lik **bez kose i brade** (ćelav), željenog spola, i izvezi ga.\n"
                "2. Odaberi ga ispod i klikni *Izgradi*. Traje nekoliko minuta i ponavlja se samo "
                "kad CIG doda nove glave.")
            tmpl_build = gr.Dropdown(temps, value=temps[0][1] if temps else None,
                                     label="Predložak (izvezeni lik)", allow_custom_value=True)
            tmpl_build_up = gr.File(label="...ili učitaj .chf", file_types=[".chf"], type="filepath")
            with gr.Row():
                force = gr.Checkbox(label="Ponovno izvezi sve glave (nakon patcha)")
                debug = gr.Checkbox(label="Spremi debug slike")
            build = gr.Button("Izgradi knjižnicu glava", variant="primary")
            build_log = gr.Textbox(label="Zapis", lines=14, autoscroll=True)

        with gr.Tab("2. Napravi lik"):
            gr.Markdown("Fotografije: dobro osvjetljenje, neutralan izraz, bez naočala, kosa "
                        "maknuta s lica. Glava okrenuta **~30° lijevo**, **ravno**, **~30° desno**.")
            with gr.Row():
                left = gr.Image(label="Lijevo", type="numpy")
                front = gr.Image(label="Sprijeda", type="numpy")
                right = gr.Image(label="Desno", type="numpy")
            with gr.Row():
                beard = gr.Radio(["Ne", "Da"], value="Ne", label="Osoba na slikama ima bradu?")
                eye_col = gr.Checkbox(value=True, label="Prenesi boju očiju sa slike")
            with gr.Row():
                name = gr.Textbox(label="Ime lika", value="Moj lik")
                tmpl = gr.Dropdown(temps, value=temps[0][1] if temps else None,
                                   label="Predložak - M/Ž određuje spol (kosa, koža se zadržavaju)",
                                   allow_custom_value=True)
                tmpl_up = gr.File(label="...ili učitaj .chf", file_types=[".chf"], type="filepath")
            with gr.Accordion("Napredno", open=False):
                reg = gr.Slider(0, 0.5, value=0.05, step=0.01,
                                label="Glatkoća (više = dijelovi lica sličniji jedan drugome)")
                sym = gr.Checkbox(label="Simetrično lice")
                swap = gr.Checkbox(value=cfg["swap_left_right"],
                                   label="Zamijeni lijevo/desno (ako rezultat izgleda zrcaljeno)")
                mode = gr.Radio(["views", "det", "geo"], value="views",
                                label="Način (views = po kutovima, preporučeno; det = stari; "
                                      "geo = eksperimentalno)")
                want_prev = gr.Checkbox(value=True, label="Napravi pregled rezultata (StarBreaker)")
            go = gr.Button("Napravi lik", variant="primary")
            result_md = gr.Markdown()
            with gr.Row():
                overlays = gr.Gallery(label="Prepoznate točke", columns=3, height=260)
                preview = gr.Gallery(label="Rezultat (kako ga igra oblikuje)", columns=2, height=260)
            heads_g = gr.Gallery(label="Glave koje su najviše korištene", columns=8, height=160)
            out_file = gr.File(label="Preuzmi .chf")
            out_path = gr.State()
            install = gr.Button("Kopiraj u Star Citizen")
            install_md = gr.Markdown()

        # The page pings the server every few seconds; when the last tab is
        # closed the pings stop and the (window-less) server shuts itself down.
        heartbeat = gr.Timer(HEARTBEAT_EVERY)
        heartbeat.tick(_heartbeat, None, None, show_progress="hidden", queue=False)

        dl.click(do_download, outputs=status)
        root_dd.change(do_root_changed, root_dd, chan_dd)
        save_game.click(do_save_game, [root_dd, chan_dd], [status, tmpl_build, tmpl])
        refresh.click(lambda: (_status_md(), gr.update(choices=_template_choices()),
                               gr.update(choices=_template_choices())),
                      outputs=[status, tmpl_build, tmpl])
        save.click(do_save_settings, [p4k, ccd, sbe], [status, tmpl_build])
        build.click(do_build, [tmpl_build, tmpl_build_up, force, debug], [build_log, status])
        go.click(do_match, [left, front, right, tmpl, tmpl_up, name, reg, sym, swap, mode, want_prev,
                            beard, eye_col],
                 [result_md, overlays, preview, heads_g, out_file, out_path])
        install.click(do_install, out_path, install_md)
    return ui


HEARTBEAT_EVERY = 5      # seconds between pings from the page
IDLE_EXIT_AFTER = 45     # seconds without any open tab before quitting
_last_ping = {"t": None}


def _heartbeat():
    import time
    _last_ping["t"] = time.time()


def _watchdog(busy):
    import os
    import time
    while True:
        time.sleep(5)
        t = _last_ping["t"]
        if t is not None and time.time() - t > IDLE_EXIT_AFTER and not busy():
            os._exit(0)


def _port_in_use(port):
    import socket
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def launch(port=7860, open_browser=True, auto_exit=False):
    import sys
    import webbrowser
    from .config import ROOT

    if _port_in_use(port):  # already running: just open it again
        if open_browser:
            webbrowser.open(f"http://127.0.0.1:{port}")
        return
    if sys.stdout is None or sys.stderr is None or auto_exit:
        # started without a console (pythonw): keep a log for troubleshooting
        log_dir = ROOT / "logs"
        log_dir.mkdir(exist_ok=True)
        f = open(log_dir / "app.log", "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = f
    if auto_exit:
        threading.Thread(target=_watchdog, args=(lambda: _BUSY["n"] > 0,),
                         daemon=True).start()
    build_ui().queue().launch(server_name="127.0.0.1", server_port=port,
                              inbrowser=open_browser, quiet=auto_exit)


_BUSY = {"n": 0}
