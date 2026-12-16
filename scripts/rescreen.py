"""Replace only a score video's picture. Verify the exact encoded audio before publishing."""

from pathlib import Path
import os
import shutil
import subprocess
import tempfile

from build import timed_score
from song import Song, check, load, sha
from notation import score_dir
from verify import video_info, inspect_xml
from movie import encode


def audio_hash(file):
    value = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(file),
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "pipe:1",
        ],
        text=True,
    ).strip()
    check(value.startswith("SHA256=") and len(value) == 71, "AAC stream could not be measured")
    return value[7:]


def redraw(args):
    folder = Path(args.folder).resolve()
    dest = args.out.expanduser()
    check(not dest.is_symlink() and not dest.exists() and dest.suffix.lower() == ".mp4", "choose a new MP4")
    dest = dest.resolve()
    check(not dest.is_relative_to(folder), "save the new movie outside the verified release")
    digests = load(folder / "hashes.json")

    def verified(rel):
        path = folder / rel
        check(
            rel in digests
            and path.resolve() == path
            and path.is_relative_to(folder)
            and path.is_file()
            and sha(path) == digests[rel],
            "unverified asset: " + rel,
        )
        return path

    meta = load(verified("release.json"))
    check(
        meta.get("format") == 2 and args.movie in meta["movies"],
        "select a listed movie from a current release",
    )
    movie = verified(args.movie)
    for name in meta["inputs"]:
        verified("project/" + name)
    s = Song(folder / "project")
    for track in s.tracks:
        if (s.root / "controls" / (track + ".csv")).exists():
            verified("project/controls/" + track + ".csv")
    if args.work is not None:
        s.cfg["work"] = args.work
    if args.title is not None:
        s.title = args.title
    if args.screen_bars is not None:
        s.cfg["screen_bars"] = args.screen_bars
    fps = args.fps if args.fps is not None else meta["fps"]
    width = meta["width"] if args.width is None else args.width
    height = meta["height"] if args.height is None else args.height
    duration = meta["movies"][args.movie]
    original = audio_hash(movie)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".rescreen-") as tmp:
        tmp = Path(tmp)
        fixed = "/" not in args.movie
        if fixed:
            k = "ensemble"
            xml = tmp / "ensemble.musicxml"
            n = timed_score(s, xml, round(duration), meta["fade"])
        else:
            k = movie.stem
            n = int(movie.parent.parent.name[:-1])
            xml = verified(f"{score_dir(n, meta['laps'])}/{k}.musicxml")
            inspect_xml(s, xml, s.members(k), n)
        for track in s.members(k):
            for base in ["master", "master/loop"] if fixed else [f"{n}x/audio"]:
                verified(f"{base}/{track}.flac")
        out = tmp / "preview.mp4"
        actual = encode(
            s,
            k,
            xml,
            movie,
            out,
            n,
            width,
            fps,
            duration if fixed else None,
            height,
            meta["fade"],
            folder / "master",
            reuse_aac=True,
        )
        check(abs(actual - duration) < 1.0e-6, "picture duration changed")
        info = video_info(out, duration, fps, True)
        check((info["width"], info["height"]) == (width, height), "incorrect picture size")
        check(audio_hash(out) == original, "encoded audio changed")
        try:
            os.link(out, dest)
        except OSError:
            with dest.open("xb") as dst, out.open("rb") as src:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            check(sha(out) == sha(dest), "movie copy mismatch")
    return dict(output=str(dest), audio_unchanged=True, aac_sha256=original, **info)
