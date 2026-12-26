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
    c = sub.add_parser("parts", help="audit every part, bar and lap, optionally lock an approved mix")
    c.add_argument("performance", type=Path, help="release folder or performance manifest (.json)")
    c.add_argument("--laps", type=int, help="release pass count (default 1), inferred for manifests")
    c.add_argument("--against", type=Path, help="approved release or manifest to compare sample by sample")
    c.add_argument("--allow", type=Path, help="limit changes to CSV part,start,stop[,channel] in clean frames")
    c.add_argument("--floor-db", type=float, default=-65, help="activity floor for worst mono fold only")
    c.add_argument("--out", required=True, type=Path, help="new report folder outside the release")
    c = cmd("spectrum", "compare a clean performance with the recording at matched times and frequencies")
    c.add_argument("--mix", required=True, type=Path)
    c.add_argument("--laps", type=int, default=1)
    c.add_argument("--bars", help="optional focus e.g. 9-12")
    c.add_argument(
        "--per-bar-hz",
        action="store_true",
        help="also write frequency bins per bar, restricted by --bars if given",
    )
    c.add_argument(
        "--gain-db", type=float, help="one fixed gain across the whole comparison (default RMS match)"
    )
    c.add_argument("--offset-ms", type=float, default=0.0, help="add to the source downbeat")
    c.add_argument("--mix-downbeat-s", type=float, help="first downbeat in a differently padded clean mix")
    c.add_argument("--detail", action="store_true", help="also scan excess, shortage and stereo across rests")
    c.add_argument("--window", default=8192, type=int)
    c.add_argument("--tag", default="spectrum", help="report folder in analysis/")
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
    c.add_argument("--channel", choices=["mid", "side", "left", "right"], default="mid")
    c.add_argument("--tag", help="keep a separately named trial")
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
    c.add_argument(
        "--diagnostics", action="store_true", help="also write first-pass dry, direct and return WAVs"
    )
    c.add_argument("--mp3", action="store_true", help="also encode clean and practice MP3s")
    c.add_argument("--height", type=int, help="even output height, otherwise 16:9")
    c.add_argument("--fade", type=float, default=2, help="last seconds to fade in fixed-duration movies")
    c = sub.add_parser("audition", help="matched A/B listening for short passages from two clean releases")
    c.add_argument("a", type=Path, help="first release folder")
    c.add_argument("b", type=Path, help="second release, or repeat the first to isolate processing")
    c.add_argument("--bars", required=True, help="printed bar range, e.g. 9-12")
    c.add_argument("--part", default="ensemble", help="all or comma-separated part/group IDs")
    c.add_argument("--out", type=Path, required=True, help="new comparison folder outside both releases")
    c.add_argument("--margin-ms", type=float, default=300, help="extra context at the beginning and end")
    for side in ("left", "right"):
        c.add_argument("--" + side, choices=("final", "dry", "direct", "return"), default="final")
    c = sub.add_parser("compare-source", help="private listening page with a recording excerpt in analysis/")
    c.add_argument("performance", type=Path, help="release folder or performance manifest (.json)")
    c.add_argument("--report", required=True, type=Path, help="analysis/<spectrum tag>/summary.json")
    c.add_argument("--bars", required=True, help="printed bar or range, e.g. 9-12")
    c.add_argument("--part", default="ensemble", help="all or comma-separated tracks/groups for solo and omit")
    c.add_argument("--lap", default=1, type=int, help="pass number in the measured mix")
    c.add_argument("--margin-ms", default=300, type=float, help="context on each side, 0–3000 ms")
    c.add_argument("--name", default="listen", help="new .html basename in the report directory")
    c = sub.add_parser("rescreen", help="redraw a release movie and copy its approved AAC bitstream")
    c.add_argument("folder", type=Path)
    c.add_argument("movie", help="relative path from release, e.g. 2x/video/ensemble.mp4")
    c.add_argument("--out", type=Path, required=True, help="new .mp4 outside the release")
    for flag in ("width", "height", "fps", "screen-bars"):
        c.add_argument("--" + flag, type=int)
    c.add_argument("--work", help="override the first line of the header")
    c.add_argument("--title", help="override the second line of the header")
    c = sub.add_parser("check", help="re-open and validate a completed self-contained release")
    c.add_argument("folder", type=Path)
    c.add_argument("--rebuild", action="store_true", help="independently regenerate and compare master PCM")
    c.add_argument("--bank", type=Path, help="same approved bank, if needed by --rebuild")
    c = sub.add_parser("pack", help="check hashes and create a new portable ZIP")
    c.add_argument("folder", type=Path)
    c.add_argument("archive", type=Path)
    c.add_argument(
        "--layout",
        choices=("standard", "practice"),
        default="standard",
        help="portable project or Japanese practice folders with a local player",
    )
    c.add_argument("--title", help="practice folder prefix (default song title)")
    c.add_argument("--edition", help="practice folder label for one pass (default 1周版)")
    return p


def run(a):
    if a.cmd == "doctor":
        libs = "numpy scipy soundfile PIL verovio cairosvg pymupdf onnxruntime".split()
        return {
            "python": platform.python_version(),
            "modules": {l: bool(importlib.util.find_spec(l)) for l in libs},
            "tools": {t: shutil.which(t) for t in ("yt-dlp", "ffmpeg", "ffprobe", "fc-match")},
            "fluid": ctypes.util.find_library("fluidsynth"),
        }
    if a.cmd == "parts":
        from parts import audit

        return audit(a)
    if a.cmd == "spectrum":
        from spectrum import measure

        return measure(
            a.project,
            a.mix,
            laps=a.laps,
            bars=a.bars,
            gain_db=a.gain_db,
            offset_ms=a.offset_ms,
            mix_downbeat_s=a.mix_downbeat_s,
            detail=a.detail,
            window=a.window,
            tag=a.tag,
            per_bar_hz=a.per_bar_hz,
        )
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
        return analysis.trace(a.project, a.track, a.stem, a.channel, a.tag)
    if a.cmd == "lint":
        from engines import control_map

        s = Song(a.project)
        return {**s.summary(), "curves": {k: len(control_map(s, k)) for k in s.tracks}}
    if a.cmd == "audition":
        from audition import compare

        return compare(a)
    if a.cmd == "compare-source":
        from source_listen import compare

        return compare(a)
    if a.cmd == "rescreen":
        from rescreen import redraw

        return redraw(a)
    if a.cmd in ("check", "pack"):
        from verify import validate

        s = Song(a.folder / "project")
        result = validate(s, a.folder)
        if a.cmd == "check":
            if a.rebuild:
                from reproduce import reproduce

                result["rebuild"] = reproduce(s, a.folder, a.bank)
            return result
        from build import pack

        return pack(a.folder, a.archive, a.layout, a.title, a.edition)
    if a.cmd == "build":
        from build import build

        return build(a)


if __name__ == "__main__":
    try:
        print(json.dumps(run(parser().parse_args()), ensure_ascii=False, indent=2))
    except (ValueError, KeyError, FileNotFoundError, subprocess.CalledProcessError) as err:
        sys.exit("yt-dlp2score: " + str(err))
