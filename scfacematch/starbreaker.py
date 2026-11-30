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

from .config import ROOT, find_data_p4k, load_config

TOOLS = ROOT / "tools" / "starbreaker"
RELEASES = "https://api.github.com/repos/diogotr7/StarBreaker/releases/latest"
OWN_RELEASE = "https://api.github.com/repos/{repo}/releases/tags/starbreaker-latest"

NEEDS_NEWER = (
    "Ova verzija StarBreakera nema naredbu 'chf to-glb' (dodana je nakon v0.3.2).\n"
    "Rješenje: klikni 'Preuzmi StarBreaker' (uzima build iz GitHub repozitorija ovog alata) "
    "ili pokreni build-starbreaker.bat.")


class StarBreakerError(Exception):
    pass


def find_exe() -> Path | None:
    cfg = load_config()
    cands = [cfg.get("starbreaker_exe"), os.environ.get("STARBREAKER_EXE")]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    if TOOLS.exists():
        p = _exe_in(TOOLS)
        if p:
            return p
    w = shutil.which("starbreaker")
    return Path(w) if w else None


def own_repo() -> str | None:
    """owner/name of this tool's GitHub repo (config or git remote)."""
    repo = load_config().get("github_repo")
    if repo:
        return repo.strip().strip("/")
    git_cfg = ROOT / ".git" / "config"
    if git_cfg.exists():
        import re
        m = re.search(r"github\.com[:/]([^/\s]+/[^/\s]+?)(?:\.git)?\s*$",
                      git_cfg.read_text(errors="ignore"), re.M)
        if m:
            return m.group(1)
    return None


def supports_to_glb(exe: Path) -> bool:
    try:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        r = subprocess.run([str(exe), "chf", "--help"], capture_output=True, text=True,
                           timeout=60, creationflags=flags)
        return "to-glb" in (r.stdout + r.stderr)
    except Exception:
        return False


def download_latest(log=print) -> Path:
    """Get a StarBreaker CLI that can export heads into tools/starbreaker.

    Prefers this repo's own "starbreaker-latest" build (made from StarBreaker's
    main branch by GitHub Actions), then the official release.
    """
    sources = []
    repo = own_repo()
    if repo:
        sources.append(OWN_RELEASE.format(repo=repo))
    sources.append(RELEASES)
    last_err = None
    for url in sources:
        try:
            exe = _download_from(url, log)
        except Exception as e:  # try next source
            last_err = e
            log(f"  {url}: {e}")
            continue
        if supports_to_glb(exe):
            return _install(exe)
        log(f"  {exe.name} iz {url} nema 'to-glb'")
        last_err = StarBreakerError(NEEDS_NEWER)
    current = find_exe()
    if current and supports_to_glb(current):
        log("Postojeći StarBreaker već podržava to-glb - zadržavam ga.")
        return current
    raise last_err or StarBreakerError(NEEDS_NEWER)


def _download_from(url: str, log) -> Path:
    with urllib.request.urlopen(url, timeout=30) as r:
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
    staging = TOOLS.parent / "starbreaker_download"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    if a["name"].lower().endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(data)).extractall(staging)
    else:
        (staging / a["name"]).write_bytes(data)
    exe = _exe_in(staging)
    if exe is None:
        raise StarBreakerError("StarBreaker je preuzet, ali ne nalazim izvršnu datoteku.")
    if sys.platform != "win32":
        exe.chmod(0o755)
    return exe


def _exe_in(folder: Path) -> Path | None:
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.name.lower() in ("starbreaker.exe", "starbreaker",
                                              "starbreaker-cli.exe", "starbreaker-cli"):
            return p
    return None


def _install(staged_exe: Path) -> Path:
    """Move a downloaded build into tools/starbreaker (replacing the old one)."""
    staging = TOOLS.parent / "starbreaker_download"
    if TOOLS.exists():
        shutil.rmtree(TOOLS)
    shutil.move(str(staging), str(TOOLS))
    exe = _exe_in(TOOLS)
    cfg = load_config()
    if cfg.get("starbreaker_exe"):
        cfg["starbreaker_exe"] = ""   # use the freshly installed one
        from .config import save_config
        save_config(cfg)
    return exe


def to_glb(chf: Path, out: Path, exe: Path | None = None, timeout: int = 600) -> Path:
    exe = exe or find_exe()
    if exe is None:
        raise StarBreakerError("StarBreaker nije pronađen. Pokreni instalaciju ili ga postavi u config.json")
    cmd = [str(exe), "chf", "to-glb", str(chf), str(out)]
    p4k = find_data_p4k()
    if p4k:
        cmd += ["--p4k", str(p4k)]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       creationflags=flags)
    if "unrecognized subcommand" in (r.stderr or ""):
        raise StarBreakerError(NEEDS_NEWER)
    if r.returncode != 0 or not out.exists():
        raise StarBreakerError((r.stderr or r.stdout or "unknown error").strip()[-2000:])
    return out
