"""Settings stored in config.json next to the project."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config.json"
LIBRARY_DIR = ROOT / "library"
OUTPUT_DIR = ROOT / "output"

DEFAULTS = {
    # Leave empty to let StarBreaker auto-detect the newest install.
    "data_p4k": "",
    "starbreaker_exe": "",
    # GitHub repo (owner/name) whose "starbreaker-latest" release has a
    # StarBreaker build with `chf to-glb`. Empty = read from git remote.
    "github_repo": "Shogy-hr/sc-face-match",
    # Where the game looks for exported characters. Empty = auto-detect.
    "custom_characters_dir": "",
    # Meshes whose names match this are not drawn when building the library.
    "exclude_mesh_regex": "hair|beard|stubble|scalp|helmet|hat|cap_|mask|glasses",
    # Swap left/right face parts if the result looks mirrored.
    "swap_left_right": False,
}

SC_ROOTS = [
    r"C:\Program Files\Roberts Space Industries\StarCitizen",
    r"D:\Program Files\Roberts Space Industries\StarCitizen",
    r"C:\Roberts Space Industries\StarCitizen",
    r"D:\Roberts Space Industries\StarCitizen",
    r"E:\Roberts Space Industries\StarCitizen",
    r"D:\StarCitizen", r"E:\StarCitizen",
]


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG.exists():
        try:
            cfg.update(json.loads(CONFIG.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            pass
    return cfg


def save_config(cfg: dict):
    CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


CHANNELS = ("LIVE", "PTU", "EPTU", "TECH-PREVIEW", "HOTFIX")


def sc_roots() -> list[Path]:
    """Every StarCitizen install folder we can find (custom library folders too)."""
    found: list[Path] = []

    def add(p):
        p = Path(p)
        if p.is_dir() and any((p / c).is_dir() for c in CHANNELS) and p not in found:
            found.append(p)

    cfg = load_config()
    if cfg.get("data_p4k"):
        add(Path(cfg["data_p4k"]).parent.parent)
    for r in SC_ROOTS:
        add(r)
    if os.name == "nt":
        import string
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            if not drive.exists():
                continue
            add(drive / "Roberts Space Industries" / "StarCitizen")
            add(drive / "StarCitizen")
            try:  # one level down, e.g. C:\Igre\Roberts Space Industries\StarCitizen
                for sub in drive.iterdir():
                    if sub.is_dir() and not sub.name.startswith(("$", "Windows")):
                        add(sub / "Roberts Space Industries" / "StarCitizen")
                        add(sub / "StarCitizen")
            except OSError:
                pass
    return found


def find_data_p4k() -> Path | None:
    """The configured Data.p4k, else the most recently updated LIVE one."""
    cfg = load_config()
    if cfg.get("data_p4k") and Path(cfg["data_p4k"]).is_file():
        return Path(cfg["data_p4k"])
    cands = []
    for root in sc_roots():
        for i, ch in enumerate(CHANNELS):
            p = root / ch / "Data.p4k"
            if p.is_file():
                # LIVE first, then newest
                cands.append((i == 0, p.stat().st_mtime, p))
    if not cands:
        return None
    return max(cands, key=lambda c: (c[0], c[1]))[2]


def custom_characters_dirs() -> list[Path]:
    """All existing CustomCharacters folders (LIVE first, then PTU/EPTU...)."""
    cfg = load_config()
    if cfg.get("custom_characters_dir"):
        p = Path(cfg["custom_characters_dir"])
        return [p] if p.exists() else []
    p4k = find_data_p4k()
    roots = ([str(p4k.parent.parent)] if p4k else []) + [str(r) for r in sc_roots()]
    out = []
    channels = CHANNELS
    for root in roots:
        for channel in channels:
            p = Path(root) / channel / "user" / "client" / "0" / "CustomCharacters"
            if p.exists() and p not in out:
                out.append(p)
    if out:
        return out
    # Fallback: any folder holding .chf files under the game's user folders
    # or the usual Windows user locations (the path has moved between patches).
    home = Path.home()
    search = [Path(r) / c / "user" for r in roots for c in channels]
    search += [home / "Documents", home / "OneDrive" / "Documents", home / "Saved Games",
               home / "AppData" / "Local" / "Star Citizen", home / "AppData" / "Roaming" / "Star Citizen"]
    for base in search:
        if not base.exists():
            continue
        try:
            for chf in base.rglob("*.chf"):
                d = chf.parent
                if d not in out and "sc-face-match" not in str(d).lower():
                    out.append(d)
                if len(out) >= 5:
                    return out
        except OSError:
            continue
    return out


def find_templates() -> list[Path]:
    """Characters the player exported from the in-game creator."""
    found = []
    for d in custom_characters_dirs():
        found += sorted(d.glob("*.chf"), key=os.path.getmtime, reverse=True)
    return found
