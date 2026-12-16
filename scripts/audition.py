"""Compare short, aligned, independent performances. Nothing here feeds back into a build."""

from base64 import b64encode
from html import escape
import io
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from mix import truepeak, db
from song import RATE, Song, check, load, sha, bounded, table

BANDS = [(30, 180), (180, 500), (500, 2000), (2000, 8000), (8000, 18000)]


class Take:
    def __init__(self, root, stage):
        self.root, self.stage = root.resolve(), stage
        self.hashes = load(self.root / "hashes.json")
        self.file("project/song.json")
        self.s = Song(self.root / "project", notes=False)

    def file(self, rel):
        path = self.root / rel
        check(
            rel in self.hashes
            and path.is_file()
            and path.resolve() == path
            and sha(path) == self.hashes[rel],
            "missing or changed asset: " + rel,
        )
        return path

    def read(self, k, i, n):
        rel = f"master/{k}.flac" if self.stage == "final" else f"diagnostics/{self.stage}/{k}.wav"
        with sf.SoundFile(self.file(rel)) as f:
            check(
                f.samplerate == RATE
                and f.channels == 2
                and f.frames == self.s.lead(False) + self.s.cycle() + self.s.tail_frames(),
                "wrong duration or format: " + rel,
            )
            f.seek(i + self.s.lead(False))
            return f.read(n, always_2d=True, dtype="float64", fill_value=0), self.hashes[rel]


def power(x):
    return np.sqrt(np.mean(np.square(x)))


def bands(x):
    for lo, hi in BANDS:
        sos = signal.butter(4, [lo, hi], fs=RATE, btype="bandpass", output="sos")
        yield power(signal.sosfilt(sos, x, axis=0))


def pair(takes, k, i, n, core, numbers):
    arrays, digests = zip(*(t.read(k, i, n) for t in takes))
    rms = [power(x[core]) for x in arrays]
    measured = min(rms) > 1.0e-6
    # Don't amplify a silent side or increase the recorded level when matching.
    match = [float(min(rms) / v) if measured else 1.0 for v in rms]
    peaks = [truepeak(x) for x in arrays]
    trim = min(1.0, 0.8 / max(*peaks, 1.0e-9))
    labels = []
    for name, x, r, t, g, h in zip("AB", arrays, rms, peaks, match, digests):
        level = [round(db(y * g), 3) for y in bands(x[core])]
        numbers.append(
            [
                k,
                name,
                round(db(r), 3),
                round(db(np.max(abs(x))), 3),
                round(db(t), 3),
                round(db(trim), 3),
                round(db(g), 3),
                measured,
                *level,
                h,
            ]
        )
        # Fade only the outer 5 ms of the comparison excerpt, after measuring it.
        x *= trim
        ramp = np.sin(np.linspace(0, np.pi / 2, min(240, len(x) // 2))) ** 2
        x[: len(ramp)] *= ramp[:, None]
        x[-len(ramp) :] *= ramp[::-1, None]
        # Embed a stereo FLAC to keep A/B switching sample-aligned even from file://.
        with io.BytesIO() as buf:
            sf.write(buf, x, RATE, format="FLAC", subtype="PCM_24")
            labels.append(b64encode(buf.getvalue()).decode("ascii"))
    data = dict(
        title=takes[0].s.labels[k],
        sources=labels,
        match=match,
        trim=trim,
        stages=[t.stage for t in takes],
        measured=bool(measured),
        levels=[round(db(v), 1) for v in rms],
        frames=n,
        rate=RATE,
        start=core.start,
        end=core.stop,
    )
    return data


def compare(args):
    takes = [Take(args.a, args.left), Take(args.b, args.right)]
    s, r = [a.s for a in takes]
    check(re.fullmatch(r"\d+(-\d+)?", args.bars), "choose a bar or range such as 9-12")
    bounds = list(map(int, args.bars.split("-")))
    first, last = bounds[0], bounds[-1]
    check(first in s.bars and first <= last <= s.n, "range outside score")
    check(
        s.order == r.order
        and all(
            (s.bars[j].meter, s.sample(s.bars[j].a), s.sample(s.bars[j].b))
            == (r.bars[j].meter, r.sample(r.bars[j].a), r.sample(r.bars[j].b))
            for j in s.order
        ),
        "align printed bars, meter and tempo before comparing",
    )
    valid = s.labels if args.left == args.right == "final" else s.tracks
    parts = list(valid) if args.part == "all" else list(dict.fromkeys(args.part.split(",")))
    check(
        all(k in valid and k in r.labels and s.members(k) == r.members(k) for k in parts),
        "choose common parts, diagnostic stages require single tracks",
    )
    margin = round(bounded(args.margin_ms, 0, 3000, "margin-ms must be 0–3000") * RATE / 1000)
    start, end = s.sample(s.bars[first].a), s.sample(s.bars[last].b)
    i = max(-min(s.lead(False), r.lead(False)), start - margin)
    n = min(s.cycle() + max(s.tail_frames(), r.tail_frames()), end + margin) - i
    check(n <= 60 * RATE, "choose a short listening passage of at most 60 seconds")
    core = slice(start - i, end - i)
    dest = args.out.expanduser().resolve()
    check(
        not args.out.is_symlink()
        and not dest.exists()
        and all(not dest.is_relative_to(t.root) for t in takes),
        "choose a new folder outside the two releases",
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    numbers, links = [], []
    template = Path(__file__).with_name("audition.html").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".listen-") as td:
        folder = Path(td) / "clips"
        folder.mkdir()
        for k in parts:
            data = pair(takes, k, i, n, core, numbers)
            data.update(bars=args.bars)
            page = template.replace(
                "/*DATA*/", json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
            )
            (folder / f"part-{k}.html").write_text(page, encoding="utf-8")
            links.append(f'<li><a href="part-{k}.html">{escape(s.labels[k])}</a></li>')
        start_page = (
            template.split("<body>")[0]
            + f"<body><main><small>LISTEN　/　A・B</small><h1>第{args.bars}小節</h1>"
        )
        start_page += "<p>同じ位置のまま A と B を切り替えられます。音量を下げてから再生してください。</p>"
        start_page += (
            "<ul>"
            + "".join(links)
            + '</ul><a href="levels.csv">音量と帯域の測定表</a></main></body></html>'
        )
        (folder / "index.html").write_text(start_page, encoding="utf-8")
        table(
            folder / "levels.csv",
            [
                "part",
                "take",
                "rms_dbfs",
                "sample_dbfs",
                "peak_dbtp_4x",
                "common_pad_db",
                "match_db",
                "matched",
                *[f"matched_{a}_{b}_dbfs" for a, b in BANDS],
                "input_sha256",
            ],
            numbers,
        )
        folder.rename(dest)
    return dict(output=str(dest / "index.html"), parts=parts, frames=n, bars=args.bars)
