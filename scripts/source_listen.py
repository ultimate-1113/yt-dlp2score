"""Private, original-first listening from the exact inputs of one spectrum report."""

from base64 import b64encode
import io
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf

from mix import truepeak
from performance import Performance
from song import RATE, Song, bounded, check, load, sha
from spectrum import Reader


def encode(samples, gain):
    with io.BytesIO() as f:
        sf.write(f, samples * gain, RATE, format="FLAC", subtype="PCM_24")
        return b64encode(f.getvalue()).decode("ascii")


def compare(args):
    report = args.report.resolve()
    root = report.parent.parent
    check(report.name == "summary.json" and root.name == "analysis" and not args.report.is_symlink(),
          "pass analysis/<spectrum tag>/summary.json")
    info = load(report)
    check(info.get("rate") == RATE and "mix_downbeat_samples" in info and
          sha(root.parent / "song.json") == info.get("score_sha256"), "remeasure this score with spectrum")
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", args.name), "choose a short listening name")
    dest = report.parent / (args.name + ".html")
    check(not dest.exists() and not dest.is_symlink(), "choose a new --name for each listening page")
    check(re.fullmatch(r"\d+(-\d+)?", args.bars), "choose a printed bar or range")
    bars = list(map(int, args.bars.split("-")))
    lap = args.lap
    take = Performance(args.performance, info["laps"])
    check(not take.release or not dest.is_relative_to(take.release), "never store a reference in a release")
    source = root / ("reference48.flac" if (root / "reference48.flac").is_file() else "reference.flac")
    check(source.resolve() == source and sha(source) == info["source_sha256"], "recording changed")
    check(sha(take.files["ensemble"]) == info["mix_sha256"], "wrong clean mix for this report")
    s = Song(root.parent, notes=False)
    first, last = bars[0], bars[-1]
    check(1 <= lap <= take.laps and first in s.bars and first <= last <= s.n
          and (lap == 1 or first >= s.repeat_from), "range outside this pass")
    offset = info["mix_downbeat_samples"] + (lap - 1) * s.period()
    selected = [w for w in take.spans if w.lap == lap and type(w.bar) is int and first <= w.bar <= last]
    check([(w.bar, w.start, w.stop) for w in selected] == [
        (b, offset + s.sample(s.bars[b].a), offset + s.sample(s.bars[b].b))
        for b in range(first, last + 1)
    ], "selected bars have a different clock; remeasure on the performance grid")
    margin = round(bounded(args.margin_ms, 0, 3000, "margin-ms must be 0–3000") * RATE / 1000)
    ref = Reader(source, info["source_downbeat_samples"] - info["mix_downbeat_samples"], True)
    start = max(0, -ref.offset, selected[0].start - margin)
    end = min(take.frames, ref.length, selected[-1].stop + margin)
    check(start <= selected[0].start and end >= selected[-1].stop, "reference stops inside the passage")
    check(0 < end - start <= 60 * RATE, "listen to at most 60 seconds including margins")
    parts = take.parts if args.part == "all" else list(dict.fromkeys(args.part.split(",")))
    check(all(k in take.files for k in parts), "unknown part or group")
    parts = [k for k in parts if k != "ensemble"]
    gain_db = bounded(info["gain_db"], -100, 100, "invalid report gain")
    gain = 10 ** (gain_db / 20)

    def read(key):
        return sf.read(take.files[key], start=start, stop=end, dtype="float64", always_2d=True)[0]

    # One gain across all buttons. Omission is a subtraction from the linear sum.
    original = ref.get(start, end).astype("d")
    mix = read("ensemble")
    peak = max(truepeak(original), gain * truepeak(mix))
    for k in parts:
        solo = read(k)
        peak = max(peak, gain * truepeak(solo), gain * truepeak(mix - solo))
    pad = min(1.0, 0.80 / max(peak, 1e-12))
    clips = [encode(original, pad), encode(mix, pad * gain)]
    clips.extend(encode(read(k), pad * gain) for k in parts)
    cfg = dict(
        rate=RATE, lap=lap, bars=args.bars, mark=selected[0].mark, frames=end - start,
        mix_start=start, source_start=start + ref.offset, cue=selected[0].start - start,
        gain_db=gain_db, common_pad=pad, parts=[take.labels[k] for k in parts], ids=parts,
        spans=[[w.start - start, w.lap, w.bar, w.mark] for w in take.spans if w.start < end and w.stop > start],
        sha256=dict(source=info["source_sha256"], report=sha(report),
                    tracks={k: sha(take.files[k]) for k in ["ensemble", *parts]}),
        clips=clips,
    )
    template = Path(__file__).with_name("source_listen.html").read_text(encoding="utf-8")
    data = json.dumps(cfg, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    with dest.open("x", encoding="utf-8") as f:
        f.write(template.replace("/*DATA*/", data))
    return dict(output=str(dest), private_reference_excerpt=True, parts=parts,
                frames=end - start, gain_db=gain_db, common_pad=pad)
