"""Executable delivery gates. Check the output, not merely the producer's counters."""

from pathlib import Path
import json, math
from song import RATE, check, Q, DIV, PPQ, sha, load
from mix import active, gaps, ticks, read_pcm, click_wave, PCM, db, sequences, truepeak
from song import table, rows
from notation import repeat_count, score_dir
import xml.etree.ElementTree as ET
import struct, subprocess
import numpy as np, soundfile as sf


def inspect_pdf(s, doc, laps, legacy=False):
    import pymupdf as fitz
    import re

    check(len(doc) > 0 and all(page.get_contents() for page in doc), "empty PDF")
    if legacy:
        return
    # Exclude the running header: a pass count alone does not tell the player where to return.
    text = "".join(
        "".join(page.get_text(clip=fitz.Rect(0, 54, page.rect.width, page.rect.height - 44)).split())
        for page in doc
    )
    if laps > 1:
        check(f"Play{laps}x" in text and f"Tom.{s.repeat_from}/{laps}.Fine" in text,
              f"missing printed repeat directions: {Path(doc.name).name}")
    else:
        check(not re.search(r"Play\d+x|Tom\.\d+/\d+\.Fine", text), "unexpected printed repeat directions")


def inspect_xml(s, path, keys, repeat, legacy=False):
    root = ET.parse(path).getroot()
    pts = root.findall("part")
    check(len(pts) == len(keys), "part count")
    total = 0
    count = repeat_count(repeat)
    repeat = count > 1
    for el, k in zip(pts, keys):
        measures = el.findall("measure")
        check([int(m.get("number")) for m in measures] == s.order, "bar count / pickup")
        starts = []
        stops = []
        seen = {}
        for m in measures:
            j = int(m.get("number"))
            bar = s.bars[j]
            for r in m.findall("barline/repeat"):
                check(r.get("direction") in ("forward", "backward"), "unknown repeat direction")
                if r.get("direction") == "backward":
                    check(int(r.get("times", "2")) == count, "wrong number of repeats")
                (starts if r.get("direction") == "forward" else stops).append(j)
            clock = 0
            previous = 0
            for el in m:
                if el.tag == "backup":
                    check(clock == int(bar.length * DIV), f"{k} bar {j}: partial lane")
                    clock -= int(el.findtext("duration"))
                    continue
                if el.tag != "note":
                    continue
                length = int(el.findtext("duration"))
                if el.find("chord") is None:
                    previous = clock
                    clock += length
                if el.find("rest") is not None:
                    continue
                noteid = el.get("id")[2:].rsplit("_", 2)[0]
                ev = s.byid[noteid]
                check(ev.track == k and ev.lane == int(el.findtext("voice")), "lane mismatch")
                start = bar.a + Q(previous, DIV)
                stop = start + Q(length, DIV)
                check(start == seen.get(noteid, ev.a), f"{noteid} bad start/tie")
                dirs = [t.get("type") for t in el.findall("tie")]
                check(
                    ("start" in dirs) == (stop < ev.b) and ("stop" in dirs) == (start > ev.a),
                    f"{ev.id} tie error",
                )
                if s.kit(k):
                    check(
                        int(el.find("instrument").get("id").rsplit("I", 1)[-1]) == ev.midi,
                        "GM map mismatch",
                    )
                else:
                    step = el.findtext("pitch/step")
                    val = 12 * (
                        int(el.findtext("pitch/octave")) + 1 - int(s.tracks[k].get("clef") == "treble8vb")
                    )
                    val += "C D EF G A B".index(step) + int(el.findtext("pitch/alter", "0"))
                    check(val == ev.midi, f"{noteid} pitch error")
                seen[noteid] = stop
            check(clock == int(bar.length * DIV), f"{k} bar {j}: missing time")
        check(
            starts == ([s.repeat_from] if repeat else []) and stops == ([s.n] if repeat else []),
            "bad repeats",
        )
        if repeat and not legacy and k == keys[0]:
            el_for = {int(m.get("number")): m for m in measures}
            at = lambda n: " ".join(
                w.text or "" for w in el_for[n].findall("direction/direction-type/words")
            )
            check(
                f"Play {count}x" in at(s.repeat_from) and f"To m. {s.repeat_from} /" in at(s.n),
                "missing repeat directions",
            )
        check(seen == {e.id: e.b for e in s.parts[k]}, f"{k} dropped or extended notes")
        total += len(seen)
    return total


def read_midi(path):
    from io import BytesIO

    r = BytesIO(path.read_bytes())
    check(r.read(4) == b"MThd", "MIDI header")
    n, fmt, cnt, division = struct.unpack(">LHHH", r.read(10))
    check((n, fmt, division) == (6, 1, PPQ), "MIDI timing")
    parts = []

    def variable(f):
        v = 0
        for _ in range(4):
            b = f.read(1)[0]
            v = (v << 7) | (b & 127)
            if b < 128:
                return v
        raise ValueError("MIDI variable length")

    for i in range(cnt):
        check(r.read(4) == b"MTrk", "MIDI track")
        length = struct.unpack(">L", r.read(4))[0]
        stream = BytesIO(r.read(length))
        time = 0
        events = []
        while stream.tell() < length:
            time += variable(stream)
            typ = stream.read(1)[0]
            if typ == 255:
                code = stream.read(1)[0]
                blob = stream.read(variable(stream))
                if code in (81, 88):
                    events.append((time, code, blob))
                continue
            n = 1 if typ >> 4 in (12, 13) else 2
            data = stream.read(n)
            if typ >> 4 in (8, 9) or (typ >> 4 == 11 and data[0] == 64):
                events.append((time, typ >> 4, *data))
        parts.append((time, events))
    return parts


def inspect_midi(s, path, laps, keys=None):
    tracks = read_midi(path)
    keys = list(s.tracks) if keys is None else keys
    check(len(tracks) == len(keys) + 1, "MIDI channels")
    stride = s.end - s.bars[s.repeat_from].a
    check(
        all(length == int((s.pick + s.end + (laps - 1) * stride) * PPQ) for length, ev in tracks),
        "MIDI length",
    )
    expected = []
    prev_meter = prev_bpm = None
    for i in range(laps):
        for j in s.order:
            if i and j < s.repeat_from:
                continue
            m = s.bars[j]
            t = int((s.pick + i * stride + m.a) * PPQ)
            if m.meter != prev_meter:
                expected.append((t, 88, bytes([m.beats, int(math.log2(m.unit)), 24, 8])))
            if m.bpm != prev_bpm:
                expected.append((t, 81, round(60000000 / m.bpm).to_bytes(3, "big")))
            prev_meter, prev_bpm = m.meter, m.bpm
    check(sorted(expected) == sorted(tracks[0][1]), "MIDI tempo/meter")
    for (k, part), (length, actual) in zip(((k, s.parts[k]) for k in keys), tracks[1:]):
        expected = []
        for lap in range(laps):
            stamp = lambda q: int((s.pick + lap * stride + q) * PPQ)
            for e in part:
                if lap and e.bar < s.repeat_from:
                    continue
                expected.extend([(stamp(e.a), 9, e.midi, e.vel), (stamp(e.b), 8, e.midi, 0)])
            for a, b in s.pedals[k]:
                if lap and b <= s.return_q:
                    continue
                expected.extend(
                    [(stamp(max(s.return_q, a) if lap else a), 11, 64, 127), (stamp(b), 11, 64, 0)]
                )
        check(sorted(expected) == sorted(actual), f"MIDI events: {k}")


def video_info(path, duration, fps, full=True):
    result = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,duration,nb_frames,avg_frame_rate,sample_rate,width,height,start_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    v, a = result["streams"]
    check(
        v["codec_name"] == "h264" and a["codec_name"] == "aac" and int(a["sample_rate"]) == RATE,
        "movie codecs",
    )
    check(
        float(Q(v["avg_frame_rate"])) == fps
        and int(v["nb_frames"]) in (math.floor(duration * fps), math.ceil(duration * fps)),
        "frame count",
    )
    check(
        abs(float(a["duration"]) - duration) < 0.025
        and abs(float(v["duration"]) - duration) <= 1 / fps + 0.002,
        "A/V drift",
    )
    check(max(abs(float(tr.get("start_time", 0))) for tr in (v, a)) < 0.01, "delayed track")
    if full:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-nostdin",
                "-threads",
                "2",
                "-i",
                str(path),
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
    return {
        "seconds": duration,
        "frames": int(v["nb_frames"]),
        "codec": "H.264/AAC",
        "width": int(v["width"]),
        "height": int(v["height"]),
    }


REST_HEADER = [
    "track",
    "kind",
    "bar",
    "start_s",
    "gap_ms",
    "before_35_db",
    "after_35_db",
    "after_160_db",
    "step_db",
    "review",
]


def rms_db(x):
    return round(db(np.sqrt(np.mean((x.astype("d") / PCM) ** 2))), 2) if len(x) else None


def rest_review(s, k, buf, loop=False):
    notes = [n for n in s.events(k) if not loop or n.bar >= s.repeat_from]
    origin = s.lead(False) + (s.sample(s.return_q) if loop else 0)
    spans = [(a - origin, b - origin) for a, b in active(s, notes)]
    if not loop:
        spans = active(s, notes)
    quiet = 0
    w, t = round(RATE * 0.035), round(RATE * 0.16)
    gate = all(s.gated(b) for b in s.members(k))
    pre = max(
        (
            round(float(s.tracks[b].get("preutter_ms", 22)) * RATE / 1000)
            for b in s.members(k)
            if s.tracks[b]["kind"] == "chiaki" and not s.gated(b)
        ),
        default=0,
    )
    out = []
    for a, b in gaps(spans, len(buf)):
        chunk = buf[a:b]
        quiet += np.count_nonzero(~np.any(chunk, axis=1))
        if gate or not a:
            check(
                not np.any(buf[a : max(a, b - (pre if spans else 0))]),
                f"unexpected signal at {k} frame {a}",
            )
        if not a:
            continue
        before = rms_db(buf[max(0, a - w) : a])
        after = rms_db(buf[a : min(b, a + w)])
        late = rms_db(buf[a + t : min(b, a + t + w)])
        step = round(after - before, 2)
        flag = (
            "gate"
            if gate
            else (
                "abrupt"
                if step < -30 and before > -55
                else "check_attack"
                if step > 9 and after > -48 and b - a >= w
                else ""
            )
        )
        where = (a + (origin if loop else 0) - s.lead(False) - 1) / RATE
        out.append(
            [
                k,
                "end" if b == len(buf) else "rest",
                s.loc(where)[0],
                round(a / RATE, 6),
                round((b - a) * 1000 / RATE, 2),
                before,
                after,
                late,
                step,
                flag,
            ]
        )
    check(not np.any(buf[-1]), f"unexpected signal at end of {k}")
    for a, b in spans:
        check(np.max(abs(buf[a:b])) > 8, f"empty phrase on {k} at {a}")
    return out, {
        "frames": len(buf),
        "zero_rest_frames": int(quiet),
        "phrases": len(spans),
        "rest_checks": len(out),
        "review": sum(r[-1] in ("abrupt", "check_attack") for r in out),
    }


def inspect_pass(s, folder, key, laps, legacy=False):
    """Read back clean, practice and overlapping return paths in bounded memory."""
    master = folder / "master"
    base = read_pcm(master / (key + ".flac"))
    cut = len(base) - s.tail_frames()
    first = s.lead(False)
    loop = base[first:] if legacy else read_pcm(master / "loop" / (key + ".flac"))
    d = folder / f"{laps}x"
    shift = s.lead(True) - first
    marks = list(ticks(s, key, laps))
    with (
        sf.SoundFile(d / "audio" / (key + ".flac")) as clean,
        sf.SoundFile(d / "practice" / (key + ".flac")) as prac,
    ):
        for media, video in ((clean, False), (prac, True)):
            check(
                media.channels == 2
                and media.samplerate == RATE
                and media.subtype == "PCM_24"
                and media.frames == s.lead(video) + s.body_frames(laps) + s.tail_frames(),
                f"bad pass format or length {laps}x/{key}",
            )
        index = 0

        def read(ref, lead=False):
            nonlocal index
            n = len(ref)
            if not lead:
                cmp = clean.read(n, dtype="int32", always_2d=True) >> 8
                check(np.array_equal(cmp, ref), f"changed performance {laps}x/{key} at {clean.tell() - n}")
            pos = prac.tell()
            actual = prac.read(n, dtype="int32", always_2d=True) >> 8
            resid = actual - ref
            while index < len(marks) and marks[index][0] < pos + n:
                on, strong, length = marks[index]
                i, j = max(on, pos), min(on + length, pos + n)
                if legacy:
                    if on >= pos:
                        check(np.max(abs(resid[i - pos : j - pos])) > 80000, "missing click")
                    resid[i - pos : j - pos] = 0
                else:
                    resid[i - pos : j - pos] -= click_wave(strong, length)[i - on : j - on]
                if on + length > pos + n:
                    break
                index += 1
            check(not np.any(resid), f"unexpected signal in practice {laps}x/{key} at {pos}")

        if shift:
            read(np.zeros((shift, 2), "int32"), True)
        read(base[:cut])
        remain = base[cut:].copy()
        for repeat in range(laps - 1):
            section = loop.copy()
            if not legacy:
                section[: len(remain)] += remain
            read(section[: s.period()])
            remain = section[s.period() :].copy()
        if len(remain):
            read(remain)
        check(
            index == len(marks) and prac.tell() == prac.frames and clean.tell() == clean.frames,
            "unverified samples or clicks",
        )
    return marks


def check_sum(s, files, key, expected):
    # Compare integer samples before any codec conversion. A grouped stem never contributes twice.
    total = np.zeros(expected.shape, "int64")
    for member in s.members(key):
        total += read_pcm(files / (member + ".flac"))
    error = int(np.max(abs(total - expected)))
    check(error == 0, f"{key} does not equal the sum of the individual stems ({error} LSB)")
    return error


def inspect_codec(path, pcm, movie=False, duration=None, fade=0, decode=True):
    """Decode AAC/MP3 and compare at zero lag. Lossy echoes beside silence are reported separately."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        "-threads",
        "2",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-f",
        "f32le",
        "pipe:1",
    ]
    if movie and decode:
        cmd += ["-map", "0:v:0", "-an", "-f", "null", "-"]
    peak, worst, count, matches = 0.0, 1.0, 0, 0
    xx = yy = xy = 0.0
    with sf.SoundFile(pcm) as ref, subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        stop = round(duration * RATE) if duration is not None else ref.frames
        try:
            while count < stop:
                size = min(RATE, stop - count)
                raw = proc.stdout.read(size * 8)
                check(len(raw) == size * 8, f"short codec stream at {count} in {path.name}")
                b = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
                a = ref.read(size, dtype="float32", always_2d=True)
                check(len(a) == size, "short decoded reference")
                if fade and count + size > stop - fade * RATE:
                    a *= np.clip((stop - count - np.arange(size)) / (RATE * fade), 0, 1)[:, None]
                count += size
                peak = max(peak, truepeak(b))
                x, y = a.ravel(), b.ravel()
                u, v, w = map(float, (x @ x, y @ y, x @ y))
                xx += u
                yy += v
                xy += w
                if u / len(x) > 1.0e-7:
                    worst = min(worst, w / math.sqrt(max(1.0e-20, u * v)))
                    matches += 1
            extra = len(proc.stdout.read()) // 8
        finally:
            proc.stdout.close()
        check(proc.wait() == 0 and extra <= (1024 if movie else 0), f"unexpected padding in {path.name}")
    err = (xx + yy - 2 * xy) / max(1.0e-8, xx)
    score = xy / math.sqrt(max(1.0e-20, xx * yy)) if xx > 1.0e-8 else None
    check(
        np.isfinite(peak) and (err < 0.08 or (xx < 1.0e-5 and yy < 1.0e-5)),
        f"wrong source, level or alignment in {path.name}",
    )
    return dict(
        frames=count,
        padding=extra,
        peak_dbtp_4x=round(db(peak), 3),
        over_0dbtp=bool(peak >= 1.0),
        correlation=round(score, 6) if score is not None else None,
        weakest_second=round(worst, 6) if matches else None,
    )


def validate(s, folder, decode=True, writing=False):
    p = Path(folder).resolve()
    config = load(p / "release.json")
    legacy = "format" not in config
    if legacy:
        s.rest_mode = "gate"
        s.tail_s = 0
    score = json.loads(json.dumps(s.summary()))
    if legacy:
        for name in ("groups", "period", "repeat_from", "return_ties"):
            score.pop(name)
    check(config["score"] == score, "song changed after build")
    expected = config["inputs"]
    production = p / "project"
    if not legacy:
        check(config.get("format") == 2, "unsupported release format")
        allowed = {"song.json", "notes.csv"} | {"controls/" + k + ".csv" for k in s.tracks}
        actual = {
            f.relative_to(production).as_posix()
            for f in production.rglob("*")
            if f.is_file() and f.name != ".DS_Store"
        }
        check(
            {"song.json", "notes.csv"} <= set(expected) == actual <= allowed,
            "production input list does not match the project",
        )
        movies = {f"{n}x/video/{k}.mp4" for n in config["laps"] for k in config["video"]}
        movies.update(f"ensemble-{n}s.mp4" for n in config["durations"])
        check(set(config["movies"]) == movies, "unexpected or missing video")
    check(
        all(
            (production / k).resolve().is_relative_to(production)
            and (production / k).is_file()
            and (production / k).resolve() == production / k
            and sha(production / k) == h
            for k, h in expected.items()
        ),
        "score or controls changed",
    )
    summary = {
        "musicxml": {},
        "pdf_pages": {},
        "audio": {},
        "movies": {},
        "frame_checks": decode,
        "mp3": {},
        "mix_error": 0.0,
        "review_peaks": [],
    }
    laps_list = config["laps"]
    for laps in laps_list:
        name = ("score" if laps == 1 else "repeat") if legacy else score_dir(laps, laps_list)
        for k in s.labels:
            keys = s.members(k)
            f = p / name / k
            n = (laps > 1) if legacy else laps
            count = inspect_xml(s, f.with_suffix(".musicxml"), keys, n, legacy)
            summary["musicxml"][name + "/" + k] = count
            if config["pdf"]:
                import pymupdf as fitz

                with fitz.open(f.with_suffix(".pdf")) as doc:
                    inspect_pdf(s, doc, laps, legacy)
                    summary["pdf_pages"][name + "/" + k] = len(doc)
    base = p / "master"
    total = s.lead(False) + s.cycle() + s.tail_frames()
    rests = []
    for files in [base] if legacy else [base, base / "loop"]:
        loop = files != base
        for k in [*s.tracks, *s.groups, "ensemble"]:
            buf = read_pcm(files / (k + ".flac"))
            check(len(buf) == (s.period() + s.tail_frames() if loop else total), f"wrong master time {k}")
            check(np.max(abs(buf)) < PCM * 0.999, f"clipped master {k}")
            checks, info = rest_review(s, k, buf, loop)
            if not loop:
                rests.extend(checks)
                summary["audio"][k] = info
            if config.get("diagnostics") and not loop and k in s.tracks:
                direct = sf.read(p / "diagnostics/direct" / (k + ".wav"), always_2d=True)[0]
                ret = sf.read(p / "diagnostics/return" / (k + ".wav"), always_2d=True)[0]
                check(np.max(abs(direct + ret - buf / PCM)) < 0.00001, f"bad effect returns for {k}")
            if k in s.tracks:
                continue
            if legacy:
                residual = buf.astype("int64")
                for member in s.tracks:
                    residual -= read_pcm(files / (member + ".flac"))
                summary["mix_error"] = float(np.max(abs(residual))) / PCM
                check(summary["mix_error"] <= (len(s.tracks) + 2) * 2.0**-22, "legacy mix mismatch")
            else:
                check_sum(s, files, k, buf)
    if writing:
        table(p / "rests.csv", REST_HEADER, rests)
    for laps in laps_list:
        d = p / f"{laps}x"
        inspect_midi(s, d / "score.mid", laps)
        expected_clicks = []
        for k in s.labels:
            if not legacy and k != "ensemble":
                inspect_midi(s, d / "midi" / (k + ".mid"), laps, s.members(k))
            marks = inspect_pass(s, p, k, laps, legacy)
            expected_clicks.extend((k, a, int(strong), n) for a, strong, n in marks)
            if config.get("mp3"):
                for mode in ("audio", "practice"):
                    src = d / mode / (k + ".flac")
                    mp3 = src.with_suffix(".mp3")
                    entry = inspect_codec(mp3, src)
                    label = mp3.relative_to(p).as_posix()
                    summary["mp3"][label] = entry
                    if entry["over_0dbtp"]:
                        summary["review_peaks"].append(label)
        if not legacy:
            actual = [
                (v["track"], int(v["on"]), int(v["downbeat"]), int(v["frames"]))
                for v in rows(d / "clicks.csv")
            ]
            check(expected_clicks == actual, "incorrect click table")
            cells = [tuple(int(x) for x in r.values()) for r in rows(d / "bars.csv")]
            check(cells == list(sequences(s, laps)), "incorrect bar table")
            events = [
                (int(r["pass"]), r["id"], int(r["clean_on"]), int(r["clean_off"]), int(r["held_to"]))
                for r in rows(d / "events.csv")
            ]
            check(events == s.times(laps), "incorrect performance table")
    for rel, time in config["movies"].items():
        path = p / rel
        summary["movies"][rel] = info = video_info(path, time, config["fps"], decode and legacy)
        if not legacy:
            check(
                (info["width"], info["height"]) == (config["width"], config["height"]),
                "wrong movie dimensions",
            )
        if legacy or not decode:
            continue
        timed = "/" not in rel
        if timed:
            from mix import write_pass
            import tempfile

            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "long.flac"
                write_pass(s, base, "ensemble", src, s.laps_for(round(time * RATE)), True, True)
                info["audio"] = inspect_codec(path, src, True, time, min(config["fade"], time / 2))
        else:
            src = path.parent.parent / "practice" / (path.stem + ".flac")
            info["audio"] = inspect_codec(path, src, True)
        if info["audio"]["over_0dbtp"]:
            summary["review_peaks"].append(rel)
    if not writing and (p / "hashes.json").is_file():
        hashes = load(p / "hashes.json")
        actual = {
            f.relative_to(p).as_posix()
            for f in p.rglob("*")
            if f.is_file() and f != p / "hashes.json" and f.name != ".DS_Store"
        }
        check(
            set(hashes) == actual and not any(f.is_symlink() for f in p.rglob("*")),
            "release contents changed",
        )
        check(
            all(
                (p / key).resolve().is_relative_to(p.resolve())
                and (p / key).is_file()
                and not (p / key).is_symlink()
                and sha(p / key) == value
                for key, value in hashes.items()
            ),
            "output checksum mismatch",
        )
    elif not writing:
        check(False, "missing hashes.json")
    return summary
