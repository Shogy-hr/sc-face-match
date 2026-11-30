"""Thin wrapper around the StarBreaker CLI (https://github.com/diogotr7/StarBreaker).

Only `starbreaker chf to-glb` is used: it turns a .chf into the DNA-shaped
head mesh using the game's own Data.p4k.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from .config import ROOT, load_config

TOOLS = ROOT / "tools" / "starbreaker"
RELEASES = "https://api.github.com/repos/diogotr7/StarBreaker/releases/latest"


class StarBreakerError(Exception):
    pass


def find_exe() -> Path | None:
    cfg = load_config()
    cands = [cfg.get("starbreaker_exe"), os.environ.get("STARBREAKER_EXE")]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    if TOOLS.exists():
        for p in sorted(TOOLS.rglob("*")):
            if p.is_file() and p.name.lower() in ("starbreaker.exe", "starbreaker",
                                                  "starbreaker-cli.exe", "starbreaker-cli"):
                return p
    w = shutil.which("starbreaker")
    return Path(w) if w else None


def download_latest(log=print) -> Path:
    """Download the newest StarBreaker CLI release into tools/starbreaker."""
    with urllib.request.urlopen(RELEASES, timeout=30) as r:
        rel = json.load(r)
    plat = "windows" if sys.platform == "win32" else ("linux" if sys.platform.startswith("linux") else "mac")
    keys = {"windows": ("windows", "win", ".exe"), "linux": ("linux",), "mac": ("mac", "darwin")}[plat]

    def score(a):
        n = a["name"].lower()
        s = 0
        s += 4 if any(k in n for k in keys) else 0
        s += 2 if "cli" in n else 0
        s -= 3 if any(x in n for x in ("app", "setup", "msi", "installer", "src", "source")) else 0
        s += 1 if n.endswith((".zip", ".exe")) else 0
        return s

    assets = sorted(rel.get("assets", []), key=score, reverse=True)
    if not assets or score(assets[0]) < 4:
        raise StarBreakerError(
            "Nisam našao StarBreaker CLI za tvoj sustav. Preuzmi ga ručno s "
            "https://github.com/diogotr7/StarBreaker/releases i upiši putanju u config.json")
    a = assets[0]
    log(f"Preuzimam {a['name']} ({rel.get('tag_name')}) ...")
    with urllib.request.urlopen(a["browser_download_url"], timeout=300) as r:
        data = r.read()
    TOOLS.mkdir(parents=True, exist_ok=True)
    if a["name"].lower().endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(data)).extractall(TOOLS)
    else:
        (TOOLS / a["name"]).write_bytes(data)
    exe = find_exe()
    if exe is None:
        raise StarBreakerError("StarBreaker je preuzet, ali ne nalazim izvršnu datoteku u " + str(TOOLS))
    if sys.platform != "win32":
        exe.chmod(0o755)
    return exe


def to_glb(chf: Path, out: Path, exe: Path | None = None, timeout: int = 600) -> Path:
    exe = exe or find_exe()
    if exe is None:
        raise StarBreakerError("StarBreaker nije pronađen. Pokreni instalaciju ili ga postavi u config.json")
    cmd = [str(exe), "chf", "to-glb", str(chf), str(out)]
    p4k = load_config().get("data_p4k")
    if p4k:
        cmd += ["--p4k", p4k]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       creationflags=flags)
    if r.returncode != 0 or not out.exists():
        raise StarBreakerError((r.stderr or r.stdout or "unknown error").strip()[-2000:])
    return out
