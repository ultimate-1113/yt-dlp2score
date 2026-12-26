"""Optional score-independent scans of signed spectral peaks and stereo dynamics."""

import csv
from dataclasses import dataclass, fields
import math

import numpy as np

from song import RATE, table
from spatial import FIELDS, WIDTH, windows

MASS = ["overlap_numerator", "overlap_denominator", "excess_amplitude", "missing_amplitude"]


def mass(values):
    source, mix, shared = map(float, values[:3])
    return [2 * shared, source + mix, max(0.0, mix - shared), max(0.0, source - shared)]


@dataclass
class Run:
    lap: int
    first_bar: int
    last_bar: int
    direction: str
    first_center: int
    last_center: int
    windows: int
    first_hz: float
    last_hz: float
    max_diff_bar: int = 0
    max_diff_hz: float = 0
    max_diff_center: int = 0
    source_peak: float = 0
    mix_peak: float = 0
    sum_abs_diff: float = 0

    def add(self, bar, center, freq, source, mix):
        self.last_bar, self.last_center, self.last_hz = bar, center, freq
        self.windows += 1
        delta = abs(source - mix)
        if delta > abs(self.source_peak - self.mix_peak):
            self.max_diff_bar, self.max_diff_hz, self.max_diff_center = bar, freq, center
            self.source_peak, self.mix_peak = source, mix
        self.sum_abs_diff += delta


class Detail:
    # Ranking thresholds identify listening cues, never edits or missing notes.
    LIMIT = 12
    FLOOR = 10 ** (-78 / 20)
    TOL = 10 ** (3 / 20)

    def __init__(self, folder, hz, ref, gen):
        self.hz = hz
        self.step = hz[1] - hz[0]
        self.folder, self.ref, self.gen = folder, ref, gen
        self.runs, self.level_cues, self.peak_cues = {}, {}, {}
        self.rows = []
        self.lap = 0
        table(folder / "runs.csv", ["pass", *[f.name for f in fields(Run)[1:]]], [])
        table(folder / "windows.csv", [
            "pass", "bar", "source_start", "mix_start", "frames",
            *[f"{side}_{key}" for side in ("source", "mix") for key in FIELDS],
        ], [])

    def append(self, name, records):
        with (self.folder / name).open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(records)

    def levels(self, lap, bar, start, x, y):
        indices, sx = windows(x)
        _, sy = windows(y)
        self.append("windows.csv", (
            [lap, bar, start + self.ref + i, start + self.gen + i, min(WIDTH, len(x)),
             *np.round(a, 4), *np.round(b, 4)] for i, a, b in zip(indices, sx, sy)
        ))
        delta = sy[:, 0] - sx[:, 0]
        active = np.maximum(sx[:, 0], sy[:, 0]) > -65
        for direction, sign in (("missing", -1), ("excess", 1)):
            values = np.where(active, sign * delta, 0)
            j = np.argmax(values)
            t = start + indices[j]
            hit = [round((t + self.ref) / RATE, 6), t + self.gen, round(delta[j], 4)]
            self.level_cues[lap, bar, direction] = hit if values[j] > 0 else [None] * 3

    def peaks(self, lap, bar, center, source, mix):
        """Follow local maxima of the difference, including at shared pitches."""
        if lap != self.lap:
            self.flush(final=True)
            self.lap = lap
        t = int(center) + self.gen
        previous, self.runs = self.runs, {}
        floor = max(self.FLOOR, 0.01 * max(source.max(), mix.max()))
        for direction, x, y in (("missing", source, mix), ("excess", mix, source)):
            diff = x - y
            active = (x > self.TOL * y) & (x >= floor)
            active[1:] &= diff[1:] > diff[:-1]
            active[:-1] &= diff[:-1] >= diff[1:]
            candidates = np.flatnonzero(active)
            for j in candidates[np.argsort(-diff[candidates])[: self.LIMIT]]:
                freq = float(self.hz[j])
                nearest = min(
                    (key for key in previous if key[0] == direction
                     and abs(freq - key[1]) <= max(self.step, freq * (2 ** (35 / 1200) - 1))),
                    key=lambda key: abs(key[1] - freq), default=None,
                )
                row = previous.pop(nearest, None) or Run(lap, bar, bar, direction, t, t, 0, freq, freq)
                row.add(bar, t, freq, float(source[j]), float(mix[j]))
                self.runs[direction, freq] = row
        self.rows.extend(previous.values())
        if len(self.rows) >= 4096:
            self.flush()

    def flush(self, final=False):
        if final:
            self.rows.extend(self.runs.values())
            self.runs.clear()
        for row in self.rows:
            key = row.lap, row.max_diff_bar, row.direction
            if key not in self.peak_cues or self.peak_cues[key].sum_abs_diff < row.sum_abs_diff:
                self.peak_cues[key] = row
        if self.rows:
            self.append("runs.csv", (vars(row).values() for row in self.rows))
            self.rows.clear()

    def finish(self):
        self.flush(final=True)
        rows = []
        for key, level in self.level_cues.items():
            r = self.peak_cues.get(key)
            peak = [None] * 6
            if r:
                t = r.max_diff_center
                gap = 20 * math.log10(max(r.mix_peak, 1e-8) / max(r.source_peak, 1e-8))
                peak = [round((t - self.gen + self.ref) / RATE, 6), t, r.max_diff_hz, round(gap, 4),
                        r.windows, r.sum_abs_diff]
            rows.append([*key, *level, *peak])
        table(self.folder / "cues.csv", [
            "pass", "bar", "direction", "level_source_s", "level_mix_frame", "rms_delta_db",
            "peak_source_s", "peak_mix_frame", "hz", "peak_delta_db", "windows", "sum_abs_diff",
        ], rows)
