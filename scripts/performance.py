"""Read a rendered take on its actual sample clock. No synthesis and no input recording."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

import soundfile as sf

from song import RATE, Song, check, load, sha


@dataclass(frozen=True)
class Span:
    lap: int
    bar: int | str
    mark: str
    start: int
    stop: int


@dataclass(frozen=True)
class Event:
    uid: str
    part: str
    lane: int | None
    midi: int | None
    start: int
    stop: int
    hold: int


def score_spans(s, laps):
    lead = s.lead(False)
    pad = lead + s.sample(-s.pick)
    if pad:
        yield Span(1, "pad", "", 0, pad)
    for lap in range(1, laps + 1):
        offset = lead + (lap - 1) * s.period()
        for b in s.order if lap == 1 else s.lap_bars(lap):
            bar = s.bars[b]
            yield Span(lap, b, s.section_mark(b), offset + s.sample(bar.a), offset + s.sample(bar.b))
    end = lead + s.body_frames(laps)
    if s.tail_frames():
        yield Span(laps, "tail", "", end, end + s.tail_frames())


def score_events(s, laps):
    for lap, uid, start, stop, hold in s.times(laps):
        n = s.byid[uid]
        yield Event(uid, n.track, n.lane, None if s.kit(n.track) else n.midi, start, stop, hold)


def checked_id(key):
    check(isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key), f"invalid ID {key}")
    return key


class Performance:
    """A standard release, or an explicit timeline for split parts from another renderer."""

    def __init__(self, path, laps=None):
        path = Path(path).resolve()
        self.release = path if path.is_dir() else None
        self.inputs = {}
        if self.release:
            self.from_release(path, laps or 1)
        else:
            self.from_manifest(path)
        self.validate(laps)

    def from_release(self, root, laps):
        check(1 <= laps <= 100, "invalid laps")
        hashes = load(root / "hashes.json")

        def asset(name):
            path = root / name
            check(path.is_file() and path.resolve() == path and name in hashes and sha(path) == hashes[name],
                  f"missing or changed release asset: {name}")
            self.inputs[name] = hashes[name]
            return path

        asset("project/song.json")
        asset("project/notes.csv")
        s = Song(root / "project")
        self.spans = list(score_spans(s, laps))
        self.events = list(score_events(s, laps))
        self.parts, self.groups, self.labels = list(s.tracks), s.groups, s.labels
        self.files = {k: asset(f"{laps}x/audio/{k}.flac") for k in s.labels}
        self.fixed = {}

    def from_manifest(self, path):
        d = load(path)
        self.inputs["manifest.json"] = sha(path)
        check(isinstance(d, dict) and isinstance(d.get("parts"), dict), "expected a parts manifest")
        try:
            self.spans = [Span(*w) for w in d["spans"]]
            self.events = [Event(*e) for e in d["events"]]
            self.parts = list(d["parts"])
            self.groups = {k: v["parts"] for k, v in d.get("groups", {}).items()}
            names = {"ensemble": d["mix"], **d["parts"]}
            names.update({k: v["file"] for k, v in d.get("groups", {}).items()})
            self.files = {k: (path.parent / name).resolve() for k, name in names.items()}
            self.labels = {k: str(d.get("labels", {}).get(k, k)) for k in names}
            self.fixed = {checked_id(k): sha(path.parent / v) for k, v in d.get("fixed", {}).items()}
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid performance manifest: {exc}") from exc

    def validate(self, laps):
        keys = ["ensemble", *self.parts, *self.groups]
        check(self.parts and len({k.casefold() for k in keys}) == len(keys),
              "expected distinct IDs for parts and groups")
        check(len(set(self.files.values())) == len(keys), "each part, group and mix needs its own file")
        for k in keys:
            checked_id(k)
        for k, members in self.groups.items():
            check(isinstance(members, list) and members and len(set(members)) == len(members)
                  and set(members) <= set(self.parts), f"{k}: group must list distinct parts")
        end, previous, seen = 0, 1, set()
        for w in self.spans:
            check(all(type(i) is int for i in (w.start, w.stop, w.lap))
                  and w.start == end < w.stop and w.lap in (previous, previous + 1)
                  and (end or w.lap == 1), "timeline must cover every frame once, starting at 0 in lap 1")
            check((type(w.bar) is int and w.bar >= 0 or w.bar in ("pad", "tail"))
                  and (w.lap, w.bar) not in seen and isinstance(w.mark, str), "invalid or duplicate bar")
            check((w.bar != "pad" or not end) and (w.bar != 0 or w.lap == 1)
                  and (w.bar != "tail" or w == self.spans[-1]), "misplaced pad, pickup or tail")
            end, previous = w.stop, w.lap
            seen.add((w.lap, w.bar))
        check(end > 0 and (laps is None or previous == laps), "wrong number of passes")
        self.frames, self.laps = end, previous
        self.by_part = defaultdict(list)
        for e in self.events:
            check(e.part in self.parts and isinstance(e.uid, str) and e.uid.strip()
                  and (e.lane is None or type(e.lane) is int and e.lane > 0)
                  and (e.midi is None or type(e.midi) is int and 0 <= e.midi <= 127)
                  and all(type(i) is int for i in (e.start, e.stop, e.hold))
                  and 0 <= e.start < e.stop <= e.hold <= end, f"invalid event {e.uid}")
            self.by_part[e.part].append(e)
        for part in self.by_part.values():
            part.sort(key=lambda e: e.start)
        for k, file in self.files.items():
            check(file.is_file(), f"missing audio: {k}")
            info = sf.info(file)
            check(info.samplerate == RATE and info.frames == end and info.channels == 2
                  and info.subtype == "PCM_24" and info.format in ("WAV", "WAVEX", "FLAC"),
                  f"{k}: expected {end} frames of 48 kHz stereo PCM24 WAV/FLAC")
            if not self.release:
                self.inputs[k] = sha(file)
