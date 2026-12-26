"""Time-locked stereo amplitude, peak and level comparison. Keep all reports in analysis/."""

from collections import defaultdict
from pathlib import Path
import csv
import math
import re

import numpy as np
import soundfile as sf
from scipy import fft, signal
from scipy.optimize import linear_sum_assignment

from residuals import Detail, MASS, mass
from song import RATE, Song, check, bounded, load, save, table, sha

EDGES = [20, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000]
COLUMNS = ["overlap_pct", "level_db", "salient_count", "within_3db_pct", "over_3db_pct", "under_3db_pct"]
TOL = 10 ** (3 / 20)
HOP = 960


def percentage(part, whole):
    return round(100 * float(part) / float(whole), 5) if whole > 1.0e-12 else None


def stats(z):
    x, y, hit, ok, over, under = map(float, z)
    busy = ok + over + under
    return [
        percentage(2 * hit, x + y),
        round(20 * math.log10(y / x), 4) if min(x, y) > 1e-12 else None,
        int(busy),
        percentage(ok, busy),
        percentage(over, busy),
        percentage(under, busy),
    ]


def similarity(x, y):
    hi = np.maximum(x, y)
    lo = np.minimum(x, y)
    salient = hi >= np.maximum(10 ** (-78 / 20), hi.max(axis=1, keepdims=True) * 0.01)
    return np.stack(
        (x, y, lo, salient & (hi <= TOL * lo), salient & (y > TOL * x), salient & (x > TOL * y)), axis=2
    )


def peaks(x, hz, upper=8000):
    p = np.flatnonzero((x[1:-1] > x[2:]) & (x[1:-1] >= x[:-2])) + 1
    p = p[(hz[p] >= 20) & (hz[p] < min(8000, upper))]
    if not len(p):
        return np.array([])
    p = p[np.argsort(x[p])[::-1][:12]]
    p = p[x[p] >= max(10 ** (-72 / 20), float(x[p[0]]) * 10 ** (-32 / 20))]
    a, b, c = np.log(np.maximum(1.0e-12, [x[p - 1], x[p], x[p + 1]]))
    return hz[p] + np.clip(0.5 * (a - c) / (a - 2 * b + c + 1e-12), -0.5, 0.5) * hz[1]


def peak_pairs(f, g, spacing):
    delta = abs(f[:, None] - g[None, :])
    cost = delta / np.maximum(spacing, np.minimum(f[:, None], g[None, :]) * (2 ** (25 / 1200) - 1))
    i, j = linear_sum_assignment(np.where(cost <= 1, cost, 1000.0))
    return [len(f), len(g), int((cost[i, j] <= 1).sum())]


class Reader:
    def __init__(self, path, offset, allow_low=False):
        self.path = path
        self.offset = offset
        info = sf.info(path)
        check(
            info.samplerate == RATE or allow_low and info.samplerate == 24000,
            "spectrum expects a 48 kHz clean performance, not a practice track",
        )
        self.factor = RATE // info.samplerate
        self.length = info.frames * self.factor - offset
        check(info.channels in (1, 2), "use a mono or stereo file")
        self.channels = info.channels

    def get(self, start, end):
        # Allow zero-padding at the outside edges of the recorded waveform, never fill missing bars.
        i, j = start + self.offset, end + self.offset
        out = np.zeros((end - start, 2), "f")
        f = self.factor
        left = max(0, i // f - 32)
        right = min((self.length + self.offset) // f, (j + f - 1) // f + 32)
        if left < right:
            z, _ = sf.read(self.path, start=left, stop=right, dtype="float32", always_2d=True)
            if f != 1:
                z = signal.resample_poly(z, f, 1, axis=0)
            lo, hi = max(i, left * f), min(j, left * f + len(z))
            out[lo - i : hi - i] = z[lo - left * f : hi - left * f]
        return out


def fft_frames(x, mids, win):
    clip = np.lib.stride_tricks.sliding_window_view(x, len(win), axis=0)[mids]
    z = fft.rfft(clip * win[None, None, :], axis=-1, workers=1)
    return np.sqrt((z.real**2 + z.imag**2).mean(axis=1))


def levels(x):
    # 50 ms RMS with one short final window allowed.
    n = RATE // 20
    at = np.arange(0, len(x), n)
    powers = np.add.reduceat(np.sum(x * x, axis=1, dtype="d"), at) / (2 * np.diff(np.r_[at, len(x)]))
    return 10 * np.log10(np.maximum(1.0e-14, powers))


def measure(
    project,
    mix,
    *,
    laps=1,
    bars=None,
    gain_db=None,
    offset_ms=0,
    window=8192,
    tag="spectrum",
    per_bar_hz=False,
    mix_downbeat_s=None,
    detail=False,
):
    s = Song(project, notes=False)
    check(1 <= laps <= 100, "laps must be 1–100")
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", tag), "choose a short report tag")
    check(window in (2048, 4096, 8192, 16384), "use a 2048, 4096, 8192 or 16384 sample window")
    focus = None
    if bars:
        check(re.fullmatch(r"\d+(-\d+)?", bars), "provide a range such as 9-12")
        edges = list(map(int, bars.split("-")))
        focus = edges[0], edges[-1]
        check(focus[0] in s.bars and focus[0] <= focus[1] <= s.n, "focus outside score")
    root = s.root / "analysis"
    source = root / "reference48.flac"
    if not source.exists():
        source = root / "reference.flac"
    check(source.is_file(), "missing reference, run ingest or supply the analysis recording")
    rate = sf.info(source).samplerate
    origin = load(root / "origin.json") if (root / "origin.json").is_file() else {}
    high = min(20000, rate // 2, (origin.get("input_hz") or rate) // 2)
    check(high > 60, "insufficient recording bandwidth")
    check(Path(mix).resolve() != source.resolve(), "pass the clean stereo performance for --mix")
    folder = root / tag
    check(not folder.is_symlink(), "use a local report directory")
    has_details = any((folder / name).exists() for name in ("windows.csv", "runs.csv", "cues.csv"))
    check(not folder.exists() or not (detail or has_details), "choose a fresh --tag for detailed scans")
    shift = round(RATE * bounded(offset_ms, -30000, 30000, "offset_ms outside range") / 1000)
    ref = Reader(source, round(s.ref0 * RATE) + shift, True)
    downbeat = s.lead(False) if mix_downbeat_s is None else round(
        RATE * bounded(mix_downbeat_s, 0, 86400, "invalid mix downbeat")
    )
    gen = Reader(mix, downbeat)
    start = s.sample(-s.pick)
    end = s.body_frames(laps)
    check(
        ref.length >= end - 2 and gen.length >= end - 2 and min(ref.offset, gen.offset) + start >= -2,
        "recording or clean mix too short. Check source_downbeat_s, offset_ms and laps",
    )
    if gain_db is None:

        def energy(reader):
            return sum(
                np.square(reader.get(a, min(a + 10 * RATE, end)), dtype="d").sum()
                for a in range(start, end, 10 * RATE)
            )

        u, v = energy(ref), energy(gen)
        gain_db = 10 * math.log10(u / v) if min(u, v) > 1e-12 else 0.0
    gain_db = bounded(gain_db, -100, 100, "invalid global comparison gain")
    gain = np.float32(10 ** (gain_db / 20))
    h = window // 2
    win = signal.windows.hann(window, sym=False).astype("f")
    win *= 2 / win.sum()
    hz = fft.rfftfreq(window, 1 / RATE)
    take = np.flatnonzero((hz >= 20) & (hz < high))
    check(len(take) >= 2, "insufficient frequency bins")
    folder.mkdir(exist_ok=not detail)
    scan = Detail(folder, hz[take], ref.offset, gen.offset) if detail else None
    cuts = [f for f in EDGES if f < high] + [high]
    indexes = np.searchsorted(hz[take], cuts)
    scopes = defaultdict(lambda: np.zeros((len(take), 6), "d"))
    matches = defaultdict(lambda: np.zeros(3, dtype="int64"))
    errors = defaultdict(list)
    bar_rows, band_rows = [], []
    freq_path = folder / "bar-frequencies.csv"
    # The optional CSV is streamed, even on a long recording. Don't leave rows from an older setting.
    if per_bar_hz or freq_path.exists():
        table(freq_path, ["pass", "bar", "hz", *COLUMNS], [])
    if not focus and (folder / "focus-frequencies.csv").exists():
        table(folder / "focus-frequencies.csv", ["hz", *COLUMNS], [])
    for lap in range(1, laps + 1):
        off = (lap - 1) * s.period()
        for b in s.order if lap == 1 else s.lap_bars(lap):
            m = s.bars[b]
            a, z = off + s.sample(m.a), off + s.sample(m.b)
            centers = np.arange(HOP // 2, z - a, HOP)
            if not len(centers):
                centers = np.array([(z - a) // 2])
            x = ref.get(a - h, z + h)
            y = gen.get(a - h, z + h) * gain
            if scan:
                scan.levels(lap, b, a, x[h:-h], y[h:-h])
            level_x, level_y = levels(x[h:-h]), levels(y[h:-h])
            delta = level_y - level_x
            active = np.maximum(level_x, level_y) > -65
            mae = abs(delta[active])
            counts = np.zeros(3, "int64")
            accum = np.zeros((len(take), 6), "d")
            for j in range(0, len(centers), 64):
                ix = centers[j : j + 64]
                one, two = fft_frames(x, ix, win), fft_frames(y, ix, win)
                for center, first, last in zip(ix, one, two):
                    if scan:
                        scan.peaks(lap, b, a + center, first[take], last[take])
                    counts += peak_pairs(peaks(first, hz, high), peaks(last, hz, high), hz[1])
                accum += similarity(one[:, take], two[:, take]).sum(0, dtype="d")
            key = max((i for i in s.sections if i <= b), default=0)
            scopes_here = ["all", f"pass-{lap}"]
            if b:
                scopes_here.append("body")
            if key:
                scopes_here.append(f"section-{key}")
            if focus and focus[0] <= b <= focus[1]:
                scopes_here.append("focus")
            if per_bar_hz and (not focus or "focus" in scopes_here):
                with freq_path.open("a", encoding="utf-8", newline="") as f:
                    csv.writer(f).writerows(
                        [lap, b, round(float(freq), 6), *stats(value)]
                        for freq, value in zip(hz[take], accum)
                    )
            for area in scopes_here:
                if area in ("all", "focus"):
                    scopes[area] += accum
                else:
                    # Keep only totals for each section, even in scores with hundreds of sections.
                    if area not in scopes:
                        scopes[area] = np.zeros((1, 6), "d")
                    scopes[area][0] += accum.sum(axis=0)
                matches[area] += counts
                errors[area].extend(mae)
            bar_rows.append(
                [
                    lap,
                    b,
                    s.section_mark(b),
                    round((a + ref.offset) / RATE, 6),
                    round((a + gen.offset) / RATE, 6),
                    round((a + s.lead(True)) / RATE, 6),
                    len(centers),
                    *stats(accum.sum(axis=0)),
                    percentage(2 * counts[2], sum(counts[:2])),
                    round(float(mae.mean()), 4) if len(mae) else None,
                    *mass(accum.sum(axis=0)),
                ]
            )
            for i, (low, upper) in enumerate(zip(cuts, cuts[1:])):
                totals = accum[indexes[i] : indexes[i + 1]].sum(axis=0)
                band_rows.append([lap, b, low, upper, *stats(totals), *mass(totals)])
    if scan:
        scan.finish()
    names = [*COLUMNS, "peak_f1_pct", "rms_mae_db", *MASS]
    table(
        folder / "bars.csv",
        ["pass", "bar", "mark", "source_s", "clean_s", "video_s", "windows", *names],
        bar_rows,
    )
    table(folder / "bands.csv", ["pass", "bar", "from_hz", "until_hz", *COLUMNS, *MASS], band_rows)
    summary = {}
    for area, accum in scopes.items():
        if area in ("all", "focus"):
            table(
                folder / (area + "-frequencies.csv"),
                ["hz", *COLUMNS],
                ([round(float(f), 6), *stats(v)] for f, v in zip(hz[take], accum)),
            )
        p, q, r = matches[area]
        summary[area] = dict(
            zip(
                names,
                [
                    *stats(accum.sum(axis=0)),
                    percentage(2 * r, p + q),
                    round(float(np.mean(errors[area])), 4) if errors[area] else None,
                    *mass(accum.sum(axis=0)),
                ],
            )
        )
    info = dict(
        rate=RATE,
        window=window,
        hop=HOP,
        bin_hz=RATE / window,
        high_exclusive_hz=high,
        bins=len(take),
        source_rate=rate,
        source_downbeat_samples=ref.offset,
        mix_downbeat_samples=gen.offset,
        score_sha256=sha(s.root / "song.json"),
        detail=detail,
        offset_samples=shift,
        gain_db=gain_db,
        focus=focus,
        laps=laps,
        per_bar_hz=per_bar_hz,
        source_sha256=sha(source),
        mix_sha256=sha(mix),
        peak_tol_cents=25,
        source_nominal_hz=origin.get("input_hz"),
        areas=summary,
    )
    save(folder / "summary.json", info)
    return dict(
        output=str(folder), bins=len(take), gain_db=gain_db, all=summary["all"], focus=summary.get("focus")
    )
