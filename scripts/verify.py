"""Executable delivery gates. Check the output, not merely the producer's counters."""

from pathlib import Path
import json, math
from song import RATE, check, Q, DIV, PPQ, sha, load
from mix import active, gaps, ticks
import xml.etree.ElementTree as ET
import struct, subprocess
import numpy as np, soundfile as sf


def inspect_xml(s, path, keys, repeat):
    root = ET.parse(path).getroot()
    pts = root.findall("part")
    check(len(pts) == len(keys), "part count")
    total = 0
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
        check(starts == ([1] if repeat else []) and stops == ([s.n] if repeat else []), "bad repeats")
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


def inspect_midi(s, path, laps):
    tracks = read_midi(path)
    check(len(tracks) == len(s.tracks) + 1, "MIDI channels")
    check(all(length == int((s.pick + s.end * laps) * PPQ) for length, ev in tracks), "MIDI length")
    expected = []
    prev_meter = prev_bpm = None
    for i in range(laps):
        for j in s.order:
            if not j and i:
                continue
            m = s.bars[j]
            t = int((s.pick + i * s.end + m.a) * PPQ)
            if m.meter != prev_meter:
                expected.append((t, 88, bytes([m.beats, int(math.log2(m.unit)), 24, 8])))
            if m.bpm != prev_bpm:
                expected.append((t, 81, round(60000000 / m.bpm).to_bytes(3, "big")))
            prev_meter, prev_bpm = m.meter, m.bpm
    check(sorted(expected) == sorted(tracks[0][1]), "MIDI tempo/meter")
    for (k, part), (length, actual) in zip(s.parts.items(), tracks[1:]):
        expected = []
        for lap in range(laps):
            stamp = lambda q: int((s.pick + lap * s.end + q) * PPQ)
            for e in part:
                if lap and not e.bar:
                    continue
                expected.extend([(stamp(e.a), 9, e.midi, e.vel), (stamp(e.b), 8, e.midi, 0)])
            for a, b in s.pedals[k]:
                if lap and b <= 0:
                    continue
                expected.extend([(stamp(max(0, a) if lap else a), 11, 64, 127), (stamp(b), 11, 64, 0)])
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
    return {"seconds": duration, "frames": int(v["nb_frames"]), "codec": "H.264/AAC"}


def validate(s, folder, decode=True):
    p = Path(folder)
    config = load(p / "release.json")
    check(
        config["score"] == s.summary() or config["score"] == json.loads(json.dumps(s.summary())),
        "song changed after build",
    )
    expected = config["inputs"]
    check(
        all((s.root / k).is_file() and sha(s.root / k) == digest for k, digest in expected.items()),
        "score or controls changed",
    )
    summary = {"musicxml": {}, "pdf_pages": {}, "audio": {}, "movies": {}, "frame_checks": decode}
    parts = ["ensemble", *s.tracks]
    for name in ["score", "repeat"]:
        if not (p / name).exists():
            continue
        for k in parts:
            keys = list(s.tracks) if k == "ensemble" else [k]
            f = p / name / k
            count = inspect_xml(s, f.with_suffix(".musicxml"), keys, name == "repeat")
            summary["musicxml"][name + "/" + k] = count
            if config["pdf"]:
                import fitz

                with fitz.open(f.with_suffix(".pdf")) as doc:
                    check(len(doc) > 0 and all(len(page.get_contents()) > 0 for page in doc), "empty PDF")
                    summary["pdf_pages"][name + "/" + k] = len(doc)
    base = p / "master"
    total = s.lead(False) + s.cycle() + s.tail_frames()
    mix = np.zeros((total, 2), "d")
    for k in [*s.tracks, "ensemble"]:
        buf, rate = sf.read(base / (k + ".flac"), always_2d=True)
        check(buf.shape == (total, 2) and rate == RATE, f"wrong master time {k}")
        check(np.max(abs(buf)) < 0.999, "clipped")
        notes = s.notes if k == "ensemble" else s.parts[k]
        runs = active(s, notes)
        quiet = 0
        for a, b in gaps(runs, total):
            check(not np.any(buf[a:b]), f"unexpected signal at {k} frame {a}")
            quiet += b - a
        for a, b in runs:
            check(np.max(abs(buf[a:b])) > 1e-6, f"empty phrase on {k} at {a}")
        if k == "ensemble":
            summary["mix_error"] = float(np.max(np.abs(buf - mix)))
            check(
                summary["mix_error"] <= (len(s.tracks) + 2) * 2.0**-22,
                "mix contains signals absent from stems",
            )
        else:
            mix += buf
        summary["audio"][k] = {"frames": len(buf), "zero_rest_frames": quiet, "phrases": len(runs)}
    for laps in config["laps"]:
        d = p / (str(laps) + "x")
        inspect_midi(s, d / "score.mid", laps)
        for k in parts:
            clean, rate = sf.read(base / (k + ".flac"), always_2d=True, dtype="float32")
            cut = s.lead(False)
            for video in (False, True):
                file = d / ("practice" if video else "audio") / (k + ".flac")
                loc = s.lead(video)
                n = loc + s.cycle() * laps + s.tail_frames()
                check(
                    sf.info(file).frames == n and sf.info(file).samplerate == RATE,
                    "bad length " + file.name,
                )
                with sf.SoundFile(file) as inp:
                    marks = list(ticks(s, k, laps)) if video else []

                    def test(data, at):
                        grab = inp.read(len(data), dtype="float32", always_2d=True)
                        for onset, down, dur in marks:
                            if at <= onset < at + len(data):
                                begin = onset - at
                                z = grab[begin : begin + dur]
                                check(
                                    np.max(abs(z)) > 0.01 and not np.any(data[begin : begin + dur]),
                                    "bad click",
                                )
                                z[:] = 0
                        check(np.array_equal(data, grab), "different source outside click window " + k)

                    test(np.pad(clean[:cut], ((loc - cut, 0), (0, 0))), 0)
                    for j in range(laps):
                        test(clean[cut : cut + s.cycle()], loc + j * s.cycle())
                    test(clean[cut + s.cycle() :], loc + laps * s.cycle())
    for rel, time in config["movies"].items():
        summary["movies"][rel] = video_info(p / rel, time, config["fps"], decode)
    if (p / "hashes.json").is_file():
        hashes = load(p / "hashes.json")
        check(
            all((p / key).is_file() and sha(p / key) == value for key, value in hashes.items()),
            "output checksum mismatch",
        )
    return summary
