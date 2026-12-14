"""Build into a new release directory from a reviewed score. No import of the analysis module."""

from pathlib import Path
import json, math
from song import Song, RATE, check, save, sha, table, load
from mix import master, write_pass, sequences
from notation import scores, midi
from verify import validate
import tempfile, shutil, os, sys
import zipfile


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def html(s, folder, manifest):
    labels = {"ensemble": "合奏", **{k: t["name"] for k, t in s.tracks.items()}}
    data = dict(
        title=s.title,
        count=s.lead(True) / RATE,
        clean=s.lead(False) / RATE,
        body=s.cycle() / RATE,
        tail=s.tail_frames() / RATE,
        labels=labels,
        laps=manifest["laps"],
        passes={},
        timed=[(rel, t) for rel, t in manifest["movies"].items() if "/" not in rel],
    )
    for laps in manifest["laps"]:
        edition = {"notes": {}, "files": {}}
        data["passes"][laps] = edition
        score = "repeat" if laps > 1 else "score"
        times = s.times(laps, video=False)
        for k in labels:
            sounds = sorted(
                set(
                    round((a - s.lead(False)) / RATE, 6)
                    for i, n, a, b, c in times
                    if k == "ensemble" or s.byid[n].track == k
                )
            )
            edition["notes"][k] = sounds
            urls = {
                "audio": f"{laps}x/audio/{k}.flac",
                "practice": f"{laps}x/practice/{k}.flac",
                "xml": f"{score}/{k}.musicxml",
                "pdf": f"{score}/{k}.pdf",
                "mid": f"{laps}x/score.mid",
                "movie": f"{laps}x/video/{k}.mp4",
            }
            edition["files"][k] = {key: val for key, val in urls.items() if (folder / val).is_file()}
    template = Path(__file__).with_name("player.html").read_text(encoding="utf-8")
    txt = template.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c"))
    (folder / "index.html").write_text(txt, encoding="utf-8")


def pack(folder, archive):
    folder = Path(folder)
    archive = Path(archive)
    check(
        not archive.exists() and not archive.resolve().is_relative_to(folder.resolve()),
        "write a new zip alongside release",
    )
    files = load(folder / "hashes.json")
    check(
        set(files)
        == {
            str(p.relative_to(folder).as_posix())
            for p in folder.rglob("*")
            if p.is_file() and p.name != "hashes.json"
        },
        "release contents changed",
    )
    with zipfile.ZipFile(archive, "x", allowZip64=True) as z:
        for key in sorted([*files, "hashes.json"]):
            f = folder / key
            check(f.resolve().is_relative_to(folder.resolve()) and not f.is_symlink(), "unsafe release path")
            if key in files:
                check(sha(f) == files[key], "stale release")
            z.write(
                f,
                "score/" + key,
                zipfile.ZIP_STORED if f.suffix in (".flac", ".pdf", ".mp4") else zipfile.ZIP_DEFLATED,
            )
    with zipfile.ZipFile(archive) as z:
        check(z.testzip() is None, "bad archive")
    return {"archive": str(archive), "size": archive.stat().st_size, "sha256": sha(archive)}


def build(args):
    root = Path(args.project).resolve()
    if args.bank:
        bankroot = Path(args.bank).expanduser().resolve()
        check(
            not bankroot.is_relative_to((root / "analysis").resolve()),
            "keep instrument bank outside analysis/",
        )
    s = Song(root)
    dest = Path(args.out).expanduser().resolve() if args.out else root / "release"
    check(not dest.exists(), "output already exists. Pick --out with a new name.")
    check(not dest.is_relative_to(root / "analysis"), "keep release out of analysis/")
    dest.parent.mkdir(parents=True, exist_ok=True)
    laps = sorted(set(int(v) for v in args.laps.split(",")))
    check(all(1 <= j <= 100 for j in laps), "laps 1 through 100")
    durations = sorted(set(int(v) for v in args.seconds.split(",") if v))
    check(
        all(0 < t <= 86400 and t > s.lead(True) / RATE for t in durations),
        "fixed length must exceed count-in",
    )
    video = (
        ["ensemble", *s.tracks]
        if args.video == "all"
        else []
        if args.video == "none"
        else args.video.split(",")
    )
    check(all(k == "ensemble" or k in s.tracks for k in video), "unknown video part")
    inputs = [root / "song.json", root / "notes.csv"]
    inputs.extend(
        root / "controls" / (k + ".csv") for k in s.tracks if (root / "controls" / (k + ".csv")).is_file()
    )
    manifest = dict(
        score=s.summary(),
        laps=laps,
        fps=args.fps,
        movies={},
        pdf=not args.no_pdf,
        inputs={f.relative_to(root).as_posix(): sha(f) for f in inputs},
    )
    with tempfile.TemporaryDirectory(prefix=".score-", dir=dest.parent) as tmp:
        target = Path(tmp) / "release"
        target.mkdir()
        for f in inputs:
            rel = f.relative_to(root)
            (target / "project" / rel.parent).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target / "project" / rel)
        # Everything from here is driven by the isolated production copy.
        s = Song(target / "project")
        say("Engraving reviewed score")
        if 1 in laps:
            scores(s, target / "score", False, manifest["pdf"])
        if max(laps) > 1 or durations:
            scores(s, target / "repeat", True, manifest["pdf"])
        say("Rendering notes and gated effects")
        master(s, target / "master", args.bank)
        if video or durations:
            from movie import encode
        for n in laps:
            d = target / (str(n) + "x")
            for kind in ["audio", "practice"]:
                (d / kind).mkdir(parents=True)
            if video:
                (d / "video").mkdir()
            midi(s, list(s.tracks), d / "score.mid", n)
            table(
                d / "events.csv",
                [
                    "pass",
                    "id",
                    "track",
                    "midi",
                    "clean_on",
                    "clean_off",
                    "held_to",
                    "practice_on",
                    "practice_off",
                ],
                (
                    [
                        j,
                        id0,
                        s.byid[id0].track,
                        s.byid[id0].midi,
                        a,
                        b,
                        c,
                        a + s.lead(True) - s.lead(False),
                        b + s.lead(True) - s.lead(False),
                    ]
                    for j, id0, a, b, c in s.times(n)
                ),
            )
            table(d / "bars.csv", ["pass", "bar", "video_on", "video_off"], sequences(s, n))
            clicks = []
            for k in ["ensemble", *s.tracks]:
                wav = d / "audio" / (k + ".flac")
                practice = d / "practice" / (k + ".flac")
                if n == 1:
                    try:
                        os.link(target / "master" / (k + ".flac"), wav)
                    except OSError:
                        shutil.copyfile(target / "master" / (k + ".flac"), wav)
                else:
                    write_pass(s, target / "master", k, wav, n, False)
                marks = write_pass(s, target / "master", k, practice, n, True, True)
                clicks.extend([k, a, int(b), c] for a, b, c in marks)
                if k in video:
                    say(f"Video {n}x / {k}")
                    xml = target / ("repeat" if n > 1 else "score") / (k + ".musicxml")
                    file = d / "video" / (k + ".mp4")
                    manifest["movies"][file.relative_to(target).as_posix()] = encode(
                        s, k, xml, practice, file, n, args.width, args.fps
                    )
            table(d / "clicks.csv", ["track", "on", "downbeat", "frames"], clicks)
        for seconds in durations:
            say(f"Fixed length {seconds} s")
            count = math.ceil((seconds * RATE - s.lead(True)) / s.cycle())
            audio = Path(tmp) / "continuous.flac"
            write_pass(s, target / "master", "ensemble", audio, count, True, True)
            file = target / f"ensemble-{seconds}s.mp4"
            manifest["movies"][file.name] = encode(
                s,
                "ensemble",
                target / "repeat/ensemble.musicxml",
                audio,
                file,
                count,
                args.width,
                args.fps,
                seconds,
            )
        html(s, target, manifest)
        save(target / "release.json", manifest)
        say("Reading back notation, MIDI, audio, video and rest intervals")
        report = validate(s, target, True)
        save(target / "qa.json", report)
        save(
            target / "hashes.json",
            {p.relative_to(target).as_posix(): sha(p) for p in sorted(target.rglob("*")) if p.is_file()},
        )
        target.rename(dest)
    return {"folder": str(dest), "laps": laps, "movies": len(manifest["movies"]), "verified": True}
