"""Command line: python -m scfacematch [app|build-library|match|download-starbreaker]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scfacematch",
                                 description="Star Citizen lice iz fotografija")
    sub = ap.add_subparsers(dest="cmd")

    a = sub.add_parser("app", help="pokreni web sučelje (zadano)")
    a.add_argument("--port", type=int, default=7860)
    a.add_argument("--no-browser", action="store_true")
    a.add_argument("--auto-exit", action="store_true",
                   help="ugasi se kad se zatvori zadnja kartica preglednika")

    b = sub.add_parser("build-library", help="izgradi knjižnicu glava iz igre")
    b.add_argument("--template", required=True, type=Path, help="tvoj izvezeni .chf lik")
    b.add_argument("--force", action="store_true", help="ponovno izvezi sve glave")
    b.add_argument("--debug", action="store_true", help="spremi rendere u library/debug")

    m = sub.add_parser("match", help="napravi lik iz fotografija")
    m.add_argument("--template", required=True, type=Path)
    m.add_argument("--photos", required=True, nargs="+", type=Path, help="1-3 slike")
    m.add_argument("--name", default="")
    m.add_argument("--regularization", type=float, default=0.05)
    m.add_argument("--symmetric", action="store_true")
    m.add_argument("--swap-lr", action="store_true")
    m.add_argument("--mode", choices=["views", "det", "geo"], default="views")
    m.add_argument("--beard", action="store_true", help="osoba na slikama ima bradu")
    m.add_argument("--no-eye-color", action="store_true", help="ne prenosi boju očiju")

    c = sub.add_parser("classic", help="staro sučelje (Gradio)")
    c.add_argument("--port", type=int, default=7861)
    sub.add_parser("download-starbreaker", help="preuzmi StarBreaker CLI")
    t = sub.add_parser("selftest", help="provjeri točnost na glavama iz igre")
    t.add_argument("--template", type=Path, help=".chf lik (zadano: prvi muški/ženski iz igre)")
    t.add_argument("--female", action="store_true")
    t.add_argument("--heads", type=int, default=8)
    t.add_argument("--blends", type=int, default=4)
    t.add_argument("--refine", action="store_true", help="usporedi i fino podešavanje (sporo)")

    args = ap.parse_args(argv)
    cmd = args.cmd or "app"

    if cmd == "classic":
        from .app import launch as classic
        classic(port=args.port)
    elif cmd == "app":
        from .web import launch
        launch(port=getattr(args, "port", 7860),
               open_browser=not getattr(args, "no_browser", False),
               auto_exit=getattr(args, "auto_exit", False))
    elif cmd == "selftest":
        from .config import find_templates
        from .selftest import run
        from .web import gender_of_chf
        tpl = args.template
        if tpl is None:
            want = "F" if args.female else "M"
            tpl = next((p for p in find_templates() if gender_of_chf(p) == want), None)
            if tpl is None:
                sys.exit("Nema izvezenog lika tog spola u igri.")
        print("Predložak:", tpl)
        run(tpl, n_pure=args.heads, n_blend=args.blends, refine=args.refine)
    elif cmd == "download-starbreaker":
        from .starbreaker import download_latest
        print("StarBreaker:", download_latest())
    elif cmd == "build-library":
        from .heads import build_library
        build_library(args.template, force=args.force, debug=args.debug)
    elif cmd == "match":
        from .chf import ChfFile
        from .heads import Library, library_path
        from .pipeline import match
        lib_path = library_path(ChfFile.load(args.template))
        if not lib_path.exists():
            sys.exit("Knjižnica glava ne postoji - prvo pokreni build-library s ovim predloškom.")
        res = match([str(p) for p in args.photos], args.template, Library.load(lib_path),
                    name=args.name, regularization=args.regularization,
                    symmetric=args.symmetric, swap_lr=args.swap_lr, mode=args.mode,
                    beard=args.beard, eye_color=not args.no_eye_color)
        for w in res.warnings:
            print("UPOZORENJE:", w)
        print(f"Spremljeno: {res.chf_path}")
        print(f"Bolje od najbliže pojedinačne glave za {res.fit.improvement:.0f}%")
        for part, w in res.fit.parts.items():
            print(f"  {part:13s} " + ", ".join(f"glava {h}: {x * 100:.0f}%"
                                               for h, x in sorted(w.items(), key=lambda t: -t[1])))


if __name__ == "__main__":
    main()
