"""Canonical score. All score coordinates are exact quarter notes from the first downbeat."""

from dataclasses import dataclass, replace
from fractions import Fraction as Q
from pathlib import Path
import bisect, csv, hashlib, json, math, re

RATE = 48000
DIV = 48  # 64th notes and triplets up through 64ths
PPQ = 960
ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,55}\Z")
FIELDS = "id track lane bar at dur midi vel phones lyric art".split()
KINDS = {"sample", "synth", "drums", "chiaki", "sf2"}


def check(test, msg):
    if not test:
        raise ValueError(msg)


def q(value):
    v = Q(str(value))
    check((v * DIV).denominator == 1, f"{value} is off the 1/{DIV} grid. Use fractions like 1/3.")
    return v


def bounded(v, lo, hi, msg):
    x = float(v)
    check(math.isfinite(x) and lo <= x <= hi, msg)
    return x


def sha(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(file):
    return json.loads(Path(file).read_text(encoding="utf-8-sig"))


def save(file, content):
    Path(file).write_text(
        json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def rows(file):
    with open(file, encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def table(file, header, records):
    with open(file, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(records)


@dataclass(frozen=True)
class Bar:
    n: int
    beats: int
    unit: int
    a: Q
    b: Q
    bpm: float
    sec: float

    @property
    def meter(self):
        return f"{self.beats}/{self.unit}"

    @property
    def length(self):
        return self.b - self.a

    @property
    def main(self):
        return Q(4, self.unit)


@dataclass(frozen=True)
class Note:
    id: str
    track: str
    lane: int
    bar: int
    at: Q
    dur: Q
    midi: int
    vel: int
    phones: str
    lyric: str
    art: str
    a: Q
    b: Q
    hold: Q

    def row(self):
        return [getattr(self, k) for k in FIELDS]

    @classmethod
    def parse(cls, d, s):
        name = d["id"]
        check(ID.fullmatch(name), f"bad note ID {name}")
        tid = d["track"]
        check(tid in s.tracks, f"{name} unknown track {tid}")
        bar = int(d["bar"])
        check(bar in s.bars, f"{name} unknown bar {bar}")
        m = s.bars[bar]
        at, dur = q(d["at"]), q(d["dur"])
        a = m.a + at
        b = a + dur
        check(0 <= at < m.length and dur > 0 and b <= s.end, f"{name} starts or ends outside score")
        lane = int(d.get("lane") or "1")
        key, vel = int(d["midi"]), int(d["vel"])
        check(
            1 <= lane <= 8 and 0 <= key <= 127 and 1 <= vel <= 127, f"{name} invalid lane / MIDI / velocity"
        )
        phones = (d.get("phones") or "").strip()
        if s.tracks[tid]["kind"] == "chiaki":
            check(phones, f"{name} needs explicit phonemes")
        art = (d.get("art") or "").strip()
        check(
            art in ("", "accent", "tenuto", "staccato", "marcato", "pizz", "arco", "roll"),
            f"{name}: unknown articulation",
        )
        hold = b
        for start, stop in s.pedals[tid]:
            if start <= b < stop:
                hold = stop
        return cls(
            name, tid, lane, bar, at, dur, key, vel, phones, (d.get("lyric") or "").strip(), art, a, b, hold
        )


class Song:
    def __init__(self, root, notes=True):
        self.root = Path(root).resolve()
        c = self.cfg = load(self.root / "song.json")
        self.title = c["title"].strip()
        check(self.title, "missing title")
        self.tracks = {t["id"]: t for t in c["tracks"]}
        check(0 < len(self.tracks) == len(c["tracks"]), "missing or duplicate track")
        for tid, t in self.tracks.items():
            check(ID.fullmatch(tid) and tid.lower() not in ("ensemble", "all"), f"invalid track {tid}")
            check(t["kind"] in KINDS and t["name"], f"{tid} invalid instrument")
            check(
                t.get("clef", "treble") in ("treble", "alto", "tenor", "bass", "treble8vb", "percussion"),
                f"{tid} invalid clef",
            )
            check(0 <= int(t.get("program", 0)) <= 127, f"{tid} invalid program")
            for k, lo, hi in [
                ("db", -80, 18),
                ("pan", -1, 1),
                ("room", 0, 1),
                ("delay", 0, 1),
                ("lpf", 80, 22000),
                ("width", 0, 2),
                ("depth_db", 0, 15),
                ("comb_ms", 0.3, 32),
                ("comb_mix", 0, 0.85),
                ("drive", 0, 12),
            ]:
                if k in t:
                    bounded(t[k], lo, hi, f"{tid}: invalid {k}")
        check(len(set(k.lower() for k in self.tracks)) == len(self.tracks), "IDs must be case-unique")
        check(
            len([1 for k, t in self.tracks.items() if not self.kit(k)]) <= 15,
            "split MIDI into banks (>15 pitched tracks)",
        )
        check(sum(self.kit(k) for k in self.tracks) <= 1, "use one combined GM kit, separate lanes")
        self.pick = q(c.get("pickup_q", 0))
        self.clean = self.pick + q(c.get("pad_q", 0))
        self.count = q(c.get("count_in_q", 4))
        self.tail = q(c.get("tail_q", 0))
        check(
            0 <= self.pick <= self.clean <= self.count and self.tail >= 0,
            "invalid pickup, pad, count or tail",
        )
        self.bars = {}
        meters = []
        for item in c["meters"]:
            unit, reps = (item.split("*") + ["1"])[:2]
            top, bot = map(int, unit.split("/"))
            check(1 <= top <= 64 and bot in (1, 2, 4, 8, 16) and 1 <= int(reps) <= 10000, "invalid meter")
            meters.extend([(top, bot)] * int(reps))
        check(meters, "empty meters")
        bpm = float(c["bpm"])
        self.tempo = c.get("tempo", {})
        check(
            all(str(i) in {str(n + 1) for n in range(len(meters))} for i in self.tempo),
            "invalid tempo map bar",
        )
        pos = Q(0)
        sec = 0.0
        for i, (n, u) in enumerate(meters, 1):
            bpm = bounded(self.tempo.get(str(i), bpm), 20, 450, "BPM outside range")
            end = pos + Q(n * 4, u)
            self.bars[i] = Bar(i, n, u, pos, end, bpm, sec)
            sec += float(end - pos) * 60 / bpm
            pos = end
        self.end, self.duration, self.n = pos, sec, len(meters)
        first = self.bars[1]
        if self.pick:
            check(self.pick < first.length, "pickup must be shorter than the first bar")
            self.bars[0] = replace(first, n=0, a=-self.pick, b=Q(0), sec=-float(self.pick) * 60 / first.bpm)
        self.order = sorted(self.bars)
        self.starts = [self.bars[i].a for i in self.order]
        self.secs = [self.bars[i].sec for i in self.order]
        self.ref0 = bounded(c.get("source_downbeat_s", 0), 0, 86400, "invalid source_downbeat_s")
        self.pedals = {}
        self.auto = {}
        for k, t in self.tracks.items():
            spans = [(self.place(*a), self.place(*b)) for a, b in t.get("pedal", [])]
            check(
                all(
                    -self.pick <= a < b <= self.end and (not i or spans[i - 1][1] <= a)
                    for i, (a, b) in enumerate(spans)
                ),
                f"{k} invalid pedal spans",
            )
            self.pedals[k] = spans
            for param, points in t.get("automation", {}).items():
                limits = {
                    "db": (-80, 18),
                    "lpf": (80, 22000),
                    "room": (0, 1),
                    "pan": (-1, 1),
                    "delay": (0, 1),
                    "width": (0, 2),
                    "depth_db": (0, 15),
                    "comb_ms": (0.3, 32),
                    "comb_mix": (0, 0.85),
                    "drive": (0, 12),
                }
                check(param in limits and points, f"{k} invalid automation")
                curve = [
                    (self.seconds(self.place(b, a)), bounded(v, *limits[param], f"invalid {param}"))
                    for b, a, v in points
                ]
                check(
                    all(y[0] > x[0] for x, y in zip(curve, curve[1:])),
                    f"{k} automation times not increasing",
                )
                self.auto[k, param] = curve
        self.notes = []
        self.byid = {}
        self.parts = {k: [] for k in self.tracks}
        if notes:
            for line, d in enumerate(rows(self.root / "notes.csv"), 2):
                try:
                    r = Note.parse(d, self)
                except Exception as exc:
                    raise ValueError(f"notes.csv:{line}: {exc}") from exc
                check(r.id not in self.byid, f"duplicate ID {r.id}")
                self.byid[r.id] = r
                self.notes.append(r)
            check(self.notes, "empty score")
            self.notes.sort(key=lambda r: (r.a, r.track, r.lane, r.midi))
            for r in self.notes:
                self.parts[r.track].append(r)
            for k, part in self.parts.items():
                end = {}
                pitched = {}
                for r in part:
                    if r.lane in end:
                        prior = end[r.lane]
                        check(
                            prior.b <= r.a
                            or (
                                prior.a == r.a
                                and prior.b == r.b
                                and prior.midi != r.midi
                                and self.tracks[k]["kind"] != "chiaki"
                            ),
                            f"{prior.id} and {r.id} overlap. Use a second lane or a separate singer.",
                        )
                    end[r.lane] = r
                    check(pitched.get(r.midi, r.a) <= r.a, f"{r.id}: same pitch overlaps in one track")
                    pitched[r.midi] = r.b
                # Damp any pedalled tone when the same key is struck again.
                nextkey = {}
                for j in range(len(part) - 1, -1, -1):
                    r = part[j]
                    if r.hold > nextkey.get(r.midi, r.hold):
                        r = replace(r, hold=nextkey[r.midi])
                        self.byid[r.id] = r
                        part[j] = r
                    nextkey[r.midi] = r.a
            self.notes = [self.byid[r.id] for r in self.notes]

    def kit(self, k):
        return self.tracks[k]["kind"] == "drums" or self.tracks[k].get("clef") == "percussion"

    def place(self, bar, at):
        m = self.bars[int(bar)]
        q0 = q(at)
        check(0 <= q0 <= m.length, f"outside bar {bar} at {at}")
        return m.a + q0

    def seconds(self, x):
        if x < 0:
            return float(x) * 60 / self.bars[1].bpm
        m = self.bars[self.order[bisect.bisect_right(self.starts, x) - 1]]
        return m.sec + float(x - m.a) * 60 / m.bpm

    def loc(self, s):
        if s < 0:
            return 0, s * self.bars[1].bpm / 60
        n = self.order[bisect.bisect_right(self.secs, s) - 1]
        m = self.bars[n]
        return n, (s - m.sec) * m.bpm / 60

    def sample(self, x):
        return round(self.seconds(x) * RATE)

    def lead(self, video):
        return -self.sample(-self.count if video else -self.clean)

    def cycle(self):
        return self.sample(self.end)

    def tail_frames(self):
        return self.sample(self.end + self.tail) - self.cycle()

    def times(self, n=1, video=False):
        p = self.lead(video)
        return [
            (
                i + 1,
                r.id,
                p + self.sample(r.a) + i * self.cycle(),
                p + self.sample(r.b) + i * self.cycle(),
                p + self.sample(r.hold) + i * self.cycle(),
            )
            for i in range(n)
            for r in self.notes
            if i == 0 or r.bar
        ]

    def summary(self):
        return dict(
            title=self.title,
            tracks=len(self.tracks),
            bars=self.n,
            notes=len(self.notes),
            rate=RATE,
            clean_lead=self.lead(False),
            video_lead=self.lead(True),
            cycle=self.cycle(),
            tail=self.tail_frames(),
            body_seconds=self.duration,
            changes=[
                (b, m.meter, m.bpm)
                for b, m in self.bars.items()
                if b == 1 or (b > 1 and (m.meter, m.bpm) != (self.bars[b - 1].meter, self.bars[b - 1].bpm))
            ],
        )
