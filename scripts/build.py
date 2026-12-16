"""Build into a new release directory from a reviewed score. No import of the analysis module."""

from pathlib import Path
import json, math
from song import Song, RATE, check, save, sha, table
from mix import master, write_pass, sequences
from notation import scores, midi, score_dir, xml as write_xml
from verify import validate, inspect_xml
import subprocess
import tempfile, shutil, os, sys


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def html(s, folder, manifest, mapped=None, initial=None):
    labels = s.labels
    data = dict(
        title=s.title,
        count=s.lead(True) / RATE,
        clean=s.lead(False) / RATE,
        body=s.cycle() / RATE,
        period=s.period() / RATE,
        back=s.repeat_from,
        bars=[
            [
                m.n,
                s.sample(m.a) / RATE,
                s.section_mark(m.n) if m.n in s.sections else "",
                s.sections.get(m.n, ""),
            ]
            for m in (s.bars[i] for i in range(1, s.n + 1))
        ],
        tail=s.tail_frames() / RATE,
        labels=labels,
        laps=manifest["laps"],
        initial=initial or manifest["laps"][0],
        passes={},
        timed=[(rel, t) for rel, t in manifest["movies"].items() if "/" not in rel],
    )
    for laps in manifest["laps"]:
        edition = {"notes": {}, "files": {}}
        data["passes"][laps] = edition
        score = score_dir(laps, manifest["laps"])
        times = s.times(laps, video=False)
        for k in labels:
            sounds = sorted(
                set(
                    round((a - s.lead(False)) / RATE, 6)
                    for i, n, a, b, c in times
                    if s.byid[n].track in s.members(k)
                )
            )
            edition["notes"][k] = sounds
            urls = {
                "audio": f"{laps}x/audio/{k}.flac",
                "practice": f"{laps}x/practice/{k}.flac",
                "xml": f"{score}/{k}.musicxml",
                "pdf": f"{score}/{k}.pdf",
                "mid": f"{laps}x/score.mid" if k == "ensemble" else f"{laps}x/midi/{k}.mid",
                "mp3": f"{laps}x/audio/{k}.mp3",
                "training": f"{laps}x/practice/{k}.mp3",
                "movie": f"{laps}x/video/{k}.mp4",
            }
            edition["files"][k] = {key: val for key, val in urls.items() if (folder / val).is_file()}
    if mapped:
        data["credits"] = mapped["credits.txt"]
        data["timed"] = [(mapped[rel], t) for rel, t in data["timed"]]
        for edition in data["passes"].values():
            for links in edition["files"].values():
                for key, rel in links.items():
                    links[key] = mapped[rel]
    template = Path(__file__).with_name("player.html").read_text(encoding="utf-8")
    txt = template.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c"))
    txt = txt.replace("--ratio,16/9", "--ratio," + str(manifest["width"]) + "/" + str(manifest["height"]))
    if mapped:
        return txt
    (folder / "index.html").write_text(txt, encoding="utf-8")


def timed_score(s, file, seconds, fade=2.0):
    count = s.laps_for(seconds * RATE)
    stop = seconds * RATE - s.lead(True) - (count - 1) * s.period()
    cut = None
    if stop < s.cycle():
        m = next(s.bars[j] for j in range(1, s.n + 1) if stop <= s.sample(s.bars[j].b))
        begin, end = s.sample(m.a), s.sample(m.b)
        beat = round(1 + (stop - begin) * m.beats / (end - begin), 2)
        cut = (m.n, None if beat >= m.beats + 1 else beat, bool(fade))
    write_xml(s, list(s.tracks), file, count, cut)
    inspect_xml(s, file, list(s.tracks), count)
    return count


def pack(folder, archive, layout="standard", title=None, edition=None):
    from collection import package

    return package(Path(folder), Path(archive), html, layout, title, edition)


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
    video = list(s.labels) if args.video == "all" else [] if args.video == "none" else args.video.split(",")
    check(all(k in s.labels for k in video), "unknown video part")
    check(math.isfinite(args.fade) and args.fade >= 0, "--fade must be non-negative")
    if video or durations:
        from movie import dimensions

        dimensions(args.width, args.height, args.fps)
    inputs = [root / "song.json", root / "notes.csv"]
    inputs.extend(
        root / "controls" / (k + ".csv") for k in s.tracks if (root / "controls" / (k + ".csv")).is_file()
    )
    check(
        all(
            f.is_file() and f.resolve().is_relative_to(root) and not f.is_symlink() and f.resolve() == f
            for f in inputs
        ),
        "use local, regular production files",
    )
    manifest = dict(
        format=2,
        mp3=args.mp3,
        diagnostics=args.diagnostics,
        fade=args.fade,
        width=args.width,
        height=args.height or args.width * 9 // 16,
        video=video,
        durations=durations,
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
        for n in laps:
            scores(s, target / score_dir(n, laps), n if n > 1 else False, manifest["pdf"])
        say("Rendering instruments and independent effect returns at one fixed gain")
        master(s, target / "master", args.bank, args.diagnostics)
        if video or durations:
            from movie import encode
        for n in laps:
            d = target / (str(n) + "x")
            for kind in ["audio", "practice"]:
                (d / kind).mkdir(parents=True)
            if video:
                (d / "video").mkdir()
            midi(s, list(s.tracks), d / "score.mid", n)
            (d / "midi").mkdir()
            for key in [*s.tracks, *s.groups]:
                midi(s, s.members(key), d / "midi" / (key + ".mid"), n)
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
            for k in s.labels:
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
                if args.mp3:
                    for source in (wav, practice):
                        subprocess.run(
                            [
                                "ffmpeg",
                                "-v",
                                "error",
                                "-nostdin",
                                "-i",
                                str(source),
                                "-map_metadata",
                                "-1",
                                "-c:a",
                                "libmp3lame",
                                "-b:a",
                                "320k",
                                str(source.with_suffix(".mp3")),
                            ],
                            check=True,
                        )
            # All clean stems must exist before the first screen reads the per-staff meters.
            for k in video:
                practice = d / "practice" / (k + ".flac")
                say(f"Video {n}x / {k}")
                xml = target / score_dir(n, laps) / (k + ".musicxml")
                file = d / "video" / (k + ".mp4")
                manifest["movies"][file.relative_to(target).as_posix()] = encode(
                    s, k, xml, practice, file, n, args.width, args.fps, height=args.height
                )
            table(d / "clicks.csv", ["track", "on", "downbeat", "frames"], clicks)
        for seconds in durations:
            say(f"Fixed length {seconds} s")
            fixed_xml = Path(tmp) / "ensemble.musicxml"
            count = timed_score(s, fixed_xml, seconds, args.fade)
            audio = Path(tmp) / "continuous.flac"
            write_pass(s, target / "master", "ensemble", audio, count, True, True)
            file = target / f"ensemble-{seconds}s.mp4"
            manifest["movies"][file.name] = encode(
                s,
                "ensemble",
                fixed_xml,
                audio,
                file,
                count,
                args.width,
                args.fps,
                seconds,
                height=args.height,
                fade=args.fade,
                master_dir=target / "master",
            )
        html(s, target, manifest)
        save(target / "release.json", manifest)
        say("Reading back notation, MIDI, audio, video and rest intervals")
        report = validate(s, target, True, writing=True)
        save(target / "qa.json", report)
        save(
            target / "hashes.json",
            {p.relative_to(target).as_posix(): sha(p) for p in sorted(target.rglob("*")) if p.is_file()},
        )
        target.rename(dest)
    return {"folder": str(dest), "laps": laps, "movies": len(manifest["movies"]), "verified": True}
