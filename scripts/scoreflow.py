#!/usr/bin/env python3
"""yt-dlp2score command-line tools. See ../SKILL.md."""

import argparse, sys, platform, importlib.util, shutil, ctypes.util, subprocess
from pathlib import Path
import json
from song import Song


def parser():
    p = argparse.ArgumentParser(
        description="Reference analysis, reviewed score, fresh rendering, read-back QA"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="show installed tools and optional adapters")

    def cmd(name, info):
        c = sub.add_parser(name, help=info)
        c.add_argument("project", type=Path)
        return c

    c = cmd("ingest", "analyze one local file or permitted yt-dlp URL in a new analysis/ directory")
    c.add_argument("source")
    c = cmd("survey", "rank BPM and repeat candidates")
    c.add_argument("--period", type=float, help="approximate seconds")
    c.add_argument("--limit", type=float, default=720)
    c = cmd("review", "measure every bar and suggest missed attacks")
    c.add_argument("--mix", type=Path, help="master/ensemble.flac")
    c = cmd("effects", "find sweeps, level changes, stereo motion, delay, tails, modulation and confounds")
    c.add_argument("--stem", default="reference")
    c.add_argument("--mix", type=Path, help="optional corresponding clean 48 kHz FLAC or WAV")
    c = cmd("draft", "propose pitch events for one stem in analysis/")
    c.add_argument("track")
    c.add_argument("--stem", default="reference")
    c.add_argument("--low", type=int, default=38)
    c.add_argument("--high", type=int, default=92)
    c.add_argument("--poly", type=int, default=1)
    c.add_argument("--grid", type=int, default=4)
    c = cmd("trace", "propose monophonic numerical pitch and gain curves at 10 ms")
    c.add_argument("track")
    c.add_argument("--stem", default="reference")
    cmd("lint", "validate meter, events, automation, pedals and track IDs")
    c = cmd("build", "make a new release without the reference")
    c.add_argument("--out", type=Path)
    c.add_argument("--bank", type=Path)
    c.add_argument("--laps", default="1", help="1 or 1,2 etc.")
    c.add_argument("--video", default="ensemble", help="none, ensemble, all or comma-separated track IDs")
    c.add_argument("--seconds", default="", help="additional timed ensemble videos, e.g. 600,3600")
    c.add_argument("--width", default=1280, type=int)
    c.add_argument("--fps", default=48, type=int)
    c.add_argument("--no-pdf", action="store_true", help="engrave XML only")
    c = sub.add_parser("check", help="re-open and validate a completed self-contained release")
    c.add_argument("folder", type=Path)
    c = sub.add_parser("pack", help="check hashes and create a new portable ZIP")
    c.add_argument("folder", type=Path)
    c.add_argument("archive", type=Path)
    return p


def run(a):
    if a.cmd == "doctor":
        libs = "numpy scipy soundfile PIL verovio cairosvg fitz onnxruntime".split()
        return {
            "python": platform.python_version(),
            "modules": {l: bool(importlib.util.find_spec(l)) for l in libs},
            "tools": {t: shutil.which(t) for t in ("yt-dlp", "ffmpeg", "ffprobe", "fc-match")},
            "fluid": ctypes.util.find_library("fluidsynth"),
        }
    if a.cmd == "effects":
        from effects import audit

        return audit(a.project, a.stem, a.mix)
    if a.cmd in ("ingest", "survey", "review", "draft", "trace"):
        import analysis

        if a.cmd == "ingest":
            return analysis.ingest(a.project, a.source)
        if a.cmd == "survey":
            return analysis.survey(a.project, a.period, a.limit)
        if a.cmd == "review":
            return analysis.inspect(a.project, a.mix)
        if a.cmd == "draft":
            return analysis.draft(a.project, a.track, a.stem, a.low, a.high, a.poly, a.grid)
        return analysis.trace(a.project, a.track, a.stem)
    if a.cmd == "lint":
        return Song(a.project).summary()
    if a.cmd in ("check", "pack"):
        from verify import validate

        result = validate(Song(a.folder / "project"), a.folder)
        if a.cmd == "check":
            return result
        from build import pack

        return pack(a.folder, a.archive)
    if a.cmd == "build":
        from build import build

        return build(a)


if __name__ == "__main__":
    try:
        print(json.dumps(run(parser().parse_args()), ensure_ascii=False, indent=2))
    except (ValueError, KeyError, FileNotFoundError, subprocess.CalledProcessError) as err:
        sys.exit("yt-dlp2score: " + str(err))
