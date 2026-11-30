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
    # Game folder ("...\\Roberts Space Industries\\StarCitizen") and which
    # version inside it to use. Empty folder = auto-detect.
    "sc_root": "",
    "channel": "LIVE",
    # Advanced overrides; empty = derived from sc_root + channel.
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


def normalize_root(path) -> Path | None:
    """Accept ...\\StarCitizen, ...\\StarCitizen\\LIVE or ...\\Roberts Space Industries."""
    if not path:
        return None
    p = Path(str(path).strip().strip('"'))
    for cand in (p, p.parent, p / "StarCitizen"):
        if cand.is_dir() and any((cand / c / "Data.p4k").is_file() for c in CHANNELS):
            return cand
    return None


def channels(root: Path | None) -> list[str]:
    """Versions (LIVE, PTU, ...) installed in a game folder."""
    if root is None:
        return []
    return [c for c in CHANNELS if (root / c / "Data.p4k").is_file()]


def game_root() -> Path | None:
    """Chosen game folder, else the install with the most recently updated LIVE."""
    cfg = load_config()
    r = normalize_root(cfg.get("sc_root"))
    if r:
        return r
    best = None
    for root in sc_roots():
        for c in channels(root):
            t = ((c == "LIVE"), (root / c / "Data.p4k").stat().st_mtime)
            if best is None or t > best[0]:
                best = (t, root)
    return best[1] if best else None


def active_channel() -> str:
    cfg = load_config()
    have = channels(game_root())
    want = cfg.get("channel") or "LIVE"
    if want in have or not have:
        return want
    return "LIVE" if "LIVE" in have else have[0]


def channel_dir() -> Path | None:
    root = game_root()
    return root / active_channel() if root else None


def find_data_p4k() -> Path | None:
    cfg = load_config()
    if cfg.get("data_p4k") and Path(cfg["data_p4k"]).is_file():
        return Path(cfg["data_p4k"])
    d = channel_dir()
    if d and (d / "Data.p4k").is_file():
        return d / "Data.p4k"
    return None


def custom_characters_dirs() -> list[Path]:
    """Where the chosen game version keeps exported characters."""
    cfg = load_config()
    if cfg.get("custom_characters_dir"):
        p = Path(cfg["custom_characters_dir"])
        return [p] if p.exists() else []
    d = channel_dir()
    if d is None:
        return []
    p = d / "user" / "client" / "0" / "CustomCharacters"
    if p.exists():
        return [p]
    # The folder has moved between patches: look for .chf files under user\
    out = []
    base = d / "user"
    if base.exists():
        try:
            for chf in base.rglob("*.chf"):
                if chf.parent not in out:
                    out.append(chf.parent)
        except OSError:
            pass
    return out


def find_templates() -> list[Path]:
    """Characters the player exported from the in-game creator."""
    found = []
    for d in custom_characters_dirs():
        found += sorted(d.glob("*.chf"), key=os.path.getmtime, reverse=True)
    return found
