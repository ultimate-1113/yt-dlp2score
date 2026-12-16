"""Frame-accurate score video with percussion lookahead and an independent main beat."""

import bisect, math
from song import RATE, check, DIV
from mix import sequences, chain, read_pcm, PCM
from pathlib import Path
from collections import defaultdict
from staves import engrave, PAPER
from engines import control_map
import subprocess, shutil, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from notation import XHEAD
from functools import lru_cache

BG = "#0C1C26"
PANEL = "#112936"
LINE = "#324D5C"
TEXT = "#F4F8FB"
MUTED = "#ACC1D0"
MINT = "#55DDC3"
CORAL = "#FFA17B"
GOLD = "#FBD27A"
KIT = [CORAL, GOLD, "#79D2FF", "#D5A6FF"]
COLORS = [MINT, GOLD, "#83CBFD", "#B9A6FE", "#FFAF8B", "#86E3A9", "#FC97BE"]


@lru_cache(4)
def fontpath(lang, bold):
    if lang and os.getenv("Y2S_FONT"):
        return os.environ["Y2S_FONT"]
    if lang:
        fallback = Path("/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc")
        if fallback.exists():
            return str(fallback)
    family = "Noto Sans CJK JP:lang=ja" if lang else "DejaVu Sans"
    if bold:
        family += ":style=Bold"
    if shutil.which("fc-match"):
        return subprocess.check_output(["fc-match", "-f", "%{file}", family], text=True)
    return "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"


@lru_cache(64)
def font(n, b=False, j=False):
    return ImageFont.truetype(fontpath(j, b), n)


def text(d, x, y, v, n=16, c=TEXT, b=False, a="lm", width=None):
    label = str(v)
    size = n
    while True:
        f = font(size, b, not label.isascii())
        if not width or d.textlength(label, font=f) < width or size <= 11:
            break
        size -= 1
    if width and d.textlength(label, font=f) > width:
        while len(label) > 1 and d.textlength(label + "…", font=f) > width:
            label = label[:-1]
        label += "…"
    d.text((x, y), label, font=f, fill=c, anchor=a)


def point(d, x, y, r, color):
    d.ellipse((x - r, y - r, x + r, y + r), fill=color)


def ring_positions(length, previous, upcoming, elapsed, unit=0.5):
    """Coordinates are in quarter notes. Use the previous meter to wrap a gap crossing 12 o'clock."""
    elapsed = min(length, max(0.0, elapsed))
    hand = elapsed / length
    far = 1.0 if elapsed >= unit else 1.0 - (unit - elapsed) / previous
    cut = (elapsed - unit) / length
    return hand, far, cut if upcoming else -1.0


def lane(p):
    if p in (35, 36):
        return 0
    if p in (37, 38, 39, 40):
        return 1
    if p in XHEAD:
        return 2
    return 3


def dimensions(width, height, fps):
    height = height or width * 9 // 16
    check(
        640 <= width <= 3840 and 360 <= height <= 3840 and width % 2 == height % 2 == 0 and 12 <= fps <= 60,
        "even 640–3840 width, 360–3840 height and 12–60 fps",
    )
    check(0.5 <= width / height <= 2.4, "screen ratio must be between 1:2 and 2.4:1")
    return width, height


def clock(n):
    ds = max(0, n * 10 // RATE)
    return f"{ds // 600}:{ds // 10 % 60:02d}.{ds % 10}"


def lap_clock(s, lap, sample):
    """Measure the current traversal, ignoring count-in, pickup, ending cut and release."""
    lap = max(1, lap)
    span = s.cycle() if lap == 1 else s.period()
    start = s.lead(True) + (s.body_frames(lap - 1) if lap > 1 else 0)
    return min(span, max(0, sample - start)), span


def meters(s, k, laps, finish, fps, master=None, clean=None, fade=0.0):
    # Measure the actual musical parts, before adding the practice click.
    count = (finish * fps + RATE - 1) // RATE
    edges = np.minimum((np.arange(count + 1, dtype="int64") * RATE) // fps, finish)
    output = {}
    for name in s.members(k):
        energy = np.zeros(count, "d")
        if clean is not None:
            chunks = [read_pcm(Path(clean) / (name + ".flac"))]
        else:
            chunks = chain(
                s, read_pcm(master / (name + ".flac")), read_pcm(master / "loop" / (name + ".flac")), laps
            )
        start = s.lead(True) - s.lead(False)
        for chunk in chunks:
            n = min(len(chunk), finish - start)
            if n <= 0:
                break
            # Process in slices so a long presentation does not need a full-length PCM matrix.
            for i in range(0, n, RATE * 10):
                x = chunk[i : min(n, i + RATE * 10)].astype("d") / PCM
                a, b = start + i, start + i + len(x)
                if fade and b > finish - fade * RATE:
                    x *= np.minimum(1, (finish - np.arange(a, b)) / (fade * RATE))[:, None]
                lo = max(0, int(np.searchsorted(edges, a, "right")) - 1)
                hi = int(np.searchsorted(edges, b, "left"))
                cumulative = np.r_[0.0, np.cumsum(np.einsum("ij,ij->i", x, x) * 0.5)]
                energy[lo:hi] += np.diff(cumulative[np.clip(edges[lo : hi + 1] - a, 0, len(x))])
            start += n
        check(start >= finish, "missing meter samples")
        rms = np.sqrt(np.maximum(0, energy) / np.diff(edges))
        output[name] = np.clip((20 * np.log10(rms + 1e-10) + 65) / 63, 0, 1)
    return output


def ring(d, x, y, r, frac, steps, pre=False, drums=None):
    """Filled current hits, hollow previews, one subdivision left clear behind the hand."""

    def xy(p, radius):
        return x + math.sin(math.tau * p) * radius, y - math.cos(math.tau * p) * radius

    def box(radius):
        return x - radius, y - radius, x + radius, y + radius

    color = GOLD if pre else CORAL if drums else MINT
    scale = max(1.0, r / 168)
    ix = min(steps - 1, int(frac * steps + 1e-7))
    d.ellipse(box(r), outline=LINE, width=6)
    if drums:
        edge, look, hits, ahead, next_steps = drums
        if look > 0:
            d.arc(box(r), -90, look * 360 - 90, MINT, 5)
        for i in range(1, 6):
            d.ellipse(box(r - r * 0.078 * i), outline=LINE, width=1)
    else:
        d.arc(box(r), -90, frac * 360 - 90, color, 7)
        for i in range(steps * 4):
            if i % 4:
                d.line((xy(i / steps / 4, r - 7), xy(i / steps / 4, r - 15)), fill=LINE, width=3)

    def grid(n, front):
        for i in range(n):
            p = i / n
            if drums and (
                (front and (p > edge + 1.0e-6 or p < frac - 1.0e-6) and i != ix)
                or (not front and p > look + 1.0e-6)
            ):
                continue
            shade = MINT if not front else color if i == ix else MUTED
            point(d, *xy(p, r), (7 if i == ix and front else 4) * scale, shade)
            if n <= 18 or i % math.ceil(n / 16) == 0 or (front and i == ix):
                text(
                    d,
                    *xy(p, r + 20 * scale),
                    n - i if pre and front else i + 1,
                    round((18 if n < 13 else 14) * scale),
                    shade,
                    True,
                    "mm",
                )

    grid(steps, True)
    if drums:
        if look >= 0 and next_steps:
            grid(next_steps, False)
        for items, front in ((hits, True), (ahead, False)):
            for p, key in items:
                if not ((frac - 1.0e-6 <= p <= edge + 1.0e-6) if front else p <= look + 1.0e-6):
                    continue
                center = xy(p, r * (0.922 - lane(key) * 0.078))
                point(d, *center, 6 * scale, KIT[lane(key)])
                if not front:
                    point(d, *center, 3 * scale, PANEL)
        d.line((xy(frac, r * 0.55), xy(frac, r)), TEXT, 3)
    point(d, *xy(frac, r), 6, TEXT)
    text(
        d,
        x,
        y - int(0.065 * r),
        steps - ix if pre else ix + 1,
        int(r * (0.40 if drums else 0.62)),
        TEXT,
        True,
        "mm",
    )
    text(
        d,
        x,
        y + int(r * 0.32),
        "開始まで" if pre else f"打点  /  {steps}" if drums else "拍目",
        max(14, int(0.13 * r)),
        MUTED,
        True,
        "mm",
    )


def key_name(note):
    return "C C♯ D E♭ E F F♯ G A♭ A B♭ B".split()[note % 12] + str(note // 12 - 1)


class Film:
    def __init__(self, s, k, xml, laps, seconds=None, size=(1920, 1080), fps=30, levels=None, fade=2.0):
        self.s, self.k, self.laps, self.fps = s, k, laps, fps
        self.names = s.members(k)
        self.levels = levels
        self.all = k == "ensemble"
        self.kits = any(s.kit(n) for n in self.names)
        self.pitched = any(not s.kit(n) for n in self.names)
        self.events = s.events(k)
        self.colors = {n: COLORS[i % len(COLORS)] for i, n in enumerate(s.tracks)}
        self.bybar = defaultdict(list)
        self.hits = defaultdict(list)
        for e in self.events:
            for b in range(e.bar, s.n + 1):
                if s.bars[b].a >= e.b:
                    break
                self.bybar[b].append(e)
            if s.kit(e.track):
                f = (e.a + s.count) / s.count if e.bar == 0 else e.at / s.bars[e.bar].length
                self.hits[e.bar].append((float(f), e.midi))
        self.curves = {} if self.all else {n: control_map(s, n) for n in self.names}
        self.grid = list(sequences(s, laps))
        self.starts = [e[2] for e in self.grid]
        self.finish = round(seconds * RATE) if seconds else self.grid[-1][3]
        self.fade = min(fade, seconds / 2) if seconds else 0.0
        check(self.finish <= self.grid[-1][3], "missing score time for movie")
        # A tall frame moves the counters below the score. The two axes always use one scale.
        self.width, self.height = 1920, round(1920 * size[1] / size[0])
        self.stack = self.height > 1480
        self.multi = self.all or len(self.names) > 1
        self.left = (257 if self.stack else 154) if self.multi else 0
        self.meter_x, self.meter_w, self.meter_y, self.meter_h = (
            (28, 206, 16, 9) if self.stack else (20, 117, 9, 5)
        )
        self.right = self.width if self.stack else 1504
        self.top, self.bottom = (277, self.height - 148) if self.stack else (104, self.height - 92)
        self.split = (
            (self.bottom - min(1150, round(self.height * (0.38 if len(self.names) <= 4 else 0.325))))
            if self.stack
            else self.bottom
        )
        room = self.split - self.top
        self.next_system = self.stack and self.all and len(self.names) <= 6 and self.height > 1980
        self.paper_end = (
            (self.split if not self.next_system else self.top + room // 2)
            if self.all
            else self.top + round(room * (0.62 if len(self.names) > 1 else 0.51))
        )
        box = self.right - self.left - 36, self.paper_end - self.top - 42
        self.lines = engrave(s, k, xml, box, laps, portrait=self.stack)
        # Avoid retaining every frame of a finished video through a global lru_cache.
        self.base = lru_cache(6)(self._base)

    def next_sheet(self, lap, b):
        if not self.next_system or b < 0:
            return None
        current = self.lines[b if b or self.s.pick else 1]
        n = current.bars[-1] + 1
        lap = max(1, lap)
        if n > self.s.n:
            lap += 1
            n = self.s.repeat_from
        at = self.s.lead(True) + (lap - 1) * self.s.period() + self.s.sample(self.s.bars[n].a)
        return n if lap <= self.laps and at < self.finish else None

    def geometry(self, b, preview=None):
        i = b if b > 0 or (b == 0 and self.s.pick) else 1 if b == 0 else self.s.n
        line = self.lines[i]
        end = self.split if self.next_system and preview is None else self.paper_end
        return (
            i,
            line,
            (self.right + self.left - line.sheet.width) // 2,
            (self.top + end - line.sheet.height) // 2 + 6,
            end,
        )

    def lengths(self, j):
        if not 0 <= j < len(self.grid) or self.grid[j][2] >= self.finish:
            return None
        b = self.grid[j][1]
        if b < 0:
            return None
        m = self.s.bars[b or 1]
        return (float(m.length) if b else float(self.s.count), min(0.5, float(m.main)) if b else 0.5)

    def hit_list(self, j):
        if not self.lengths(j):
            return []
        _, bar, on, off = self.grid[j]
        return [(f, p) for f, p in self.hits[bar] if on + round(f * (off - on)) < self.finish]

    def header(self, d, b, m):
        s = self.s
        work = s.cfg.get("work") or "演奏と楽譜"
        kind = f"{len(self.names)}パート合奏" if self.all else s.labels[self.k]
        who = (
            "合奏"
            if self.all
            else "グループ"
            if self.k in s.groups
            else f"パート {list(s.tracks).index(self.k) + 1:02d}"
        )
        credit = (
            s.cfg.get("video_credit") if self.all else s.tracks.get(self.k, {}).get("video_credit")
        ) or (
            "Vocal: CHiAKi (DiffSinger)" if any(s.tracks[n]["kind"] == "chiaki" for n in self.names) else ""
        )
        upper = credit or (f"{self.laps} 周　/　" + who)
        mark = s.section_mark(m.n) if b else "予備拍"
        if self.stack:
            text(d, 40, 40, work, 34, MUTED, True, width=897)
            text(d, 38, 99, s.title, 56, TEXT, True, width=897)
            text(d, 980, 40, upper, 34, MINT if self.all else GOLD, True, width=902)
            text(d, 978, 99, kind, 50, TEXT, True, width=902)
            d.line((40, 146, 1880, 146), LINE, 3)
            d.line((1280, 165, 1280, 255), LINE, 3)
            for x, label, val, width in [
                (40, "セクション", mark or "–", 247),
                (332, "小節", f"{m.n:02} / {s.n}", 315),
                (690, "拍子", m.meter, 227),
                (955, "テンポ", f"{m.bpm:g} BPM", 286),
            ]:
                text(d, x, 181, label, 32, MUTED, True)
                text(d, x, 235, val, 45, MINT if x == 40 else TEXT, True, width=width)
            return
        for x in (441, 1504):
            d.line((x, 18, x, 86), LINE, 2)
        text(d, 30, 30, work, 18, MUTED, True, width=390)
        text(d, 29, 69, s.title, 36, TEXT, True, width=390)
        text(d, 472, 30, upper, 18, MINT if self.all else GOLD, True, width=303)
        text(d, 472, 69, kind, 28, TEXT, True, width=306)
        for x, title, val, limit in [
            (810, "セクション", mark or "–", 153),
            (993, "小節", f"{m.n:02} / {s.n}", 180),
            (1193, "拍子", m.meter, 148),
            (1365, "テンポ", f"{m.bpm:g}", 83),
        ]:
            text(d, x, 30, title, 18, MUTED, True)
            text(d, x, 68, val, 30, MINT if x == 810 else TEXT, True, width=limit)
        text(d, 1486, 72, "BPM", 15, MUTED, True, "rm")

    def roll(self, im, d, line):
        s = self.s
        base, end = self.paper_end, self.split
        d.rectangle((0, base, self.right - 1, end - 1), fill=PANEL)
        large = self.stack and end - base > 410
        xa, xb, ya, yb = (194 if large else 120), self.right - 36, base + (127 if large else 84), end - 42
        title = "実音・打点" if self.kits and self.pitched else "打点" if self.kits else "実音"
        text(d, 31, base + (47 if large else 34), title, 38 if large else 23, MINT, True)
        curve = self.pitched and any(self.curves.values())
        if curve:
            text(
                d,
                306 if large else 183,
                base + (47 if large else 35),
                "白線は音程の変化",
                30 if large else 17,
                MUTED,
            )
        numbers = line.bars
        text(
            d,
            xb,
            base + (47 if large else 34),
            f"第{numbers[0]}〜{numbers[-1]}小節" if len(numbers) > 1 else f"第{numbers[0]}小節",
            33 if large else 19,
            MUTED,
            True,
            "rm",
        )
        first, last = s.bars[numbers[0]].a, s.bars[numbers[-1]].b
        xf = lambda q: round(xa + (xb - xa) * float((q - first) / (last - first)))
        pitches = [r.midi for i in numbers for r in self.bybar[i] if not s.kit(r.track)]
        hi, lo = max(pitches or [72]) + 1, min(pitches or [60]) - 1
        if hi - lo < 6:
            hi += 2
            lo -= 2
        for i in numbers:
            m = s.bars[i]
            d.line((xf(m.a), ya - 13, xf(m.a), yb + 15), MUTED, 2)
            text(d, xf(m.a) + 9, ya - (33 if large else 18), str(i), 29 if large else 16, MUTED, True)
            for beat in range(1, m.beats):
                if m.a + beat * m.main < m.b:
                    d.line((xf(m.a + beat * m.main), ya - 7, xf(m.a + beat * m.main), yb + 10), LINE, 1)
        d.line((xb, ya - 13, xb, yb + 15), LINE, 2)
        mixed = self.kits and self.pitched
        drums_y = round(ya + (yb - ya) * 0.65) if mixed else ya
        pitch_end = drums_y - (46 if large else 23) if mixed else yb
        dy = max(1, pitch_end - ya) / (hi - lo)
        drum_dy = (yb - drums_y) / 3
        for kit in (False, True):
            if not (self.kits if kit else self.pitched):
                continue
            last_row = 3 if kit else hi - lo
            spacing = drum_dy if kit else dy
            label_size = (
                min(29 if large else 16, max(10, int(spacing - 2))) if kit else (29 if large else 16)
            )
            for j in range(last_row + 1):
                y = round((drums_y if kit else ya) + spacing * j)
                d.line((xa, y, xb, y), LINE, 1)
                skip = max(1, math.ceil((label_size + 4) / spacing))
                if not kit and j not in (0, last_row) and (j % skip or last_row - j < skip):
                    continue
                label = ["キック", "スネア", "シンバル", "タム"][j] if kit else key_name(hi - j)
                text(d, xa - 21, y, label, label_size, MUTED, True, "rm")
        drawn = set()
        for i in numbers:
            for e in self.bybar[i]:
                if e.id in drawn:
                    continue
                drawn.add(e.id)
                a, b = xf(max(first, e.a)), xf(min(last, e.b))
                kit = s.kit(e.track)
                y = drums_y + drum_dy * lane(e.midi) if kit else ya + dy * (hi - e.midi)
                h = max(3, min(18 if large else 10, (drum_dy if kit else dy) * 0.36))
                color = KIT[lane(e.midi)] if kit else self.colors[e.track]
                d.rounded_rectangle((a, y - h, max(a + 2, b - 2), y + h), min(h, 4), fill=color)
                points = self.curves[e.track].get(e.id)
                if points is not None and points.shape[1] > 1 and not kit:
                    xs = np.interp(
                        points[0] + s.seconds(e.a),
                        s.secs + [s.duration],
                        [float(x) for x in s.starts] + [float(s.end)],
                    )
                    coords = [
                        (xf(v), y - dy * delta / 100)
                        for v, delta in zip(xs, points[1])
                        if first <= v <= last
                    ]
                    if len(coords) > 1:
                        d.line(coords, TEXT, 3)
        return {i: (xf(s.bars[i].a), xf(s.bars[i].b), ya - 10, yb + 16) for i in numbers}

    def _base(self, b, origin, nxt):
        s = self.s
        i, line, ox, oy, paper_end = self.geometry(b, nxt)
        im = Image.new("RGB", (self.width, self.height), BG)
        d = ImageDraw.Draw(im)
        self.header(d, b, s.bars[i])
        if self.stack:
            d.rectangle((0, self.split, self.width, self.bottom - 1), PANEL)
        else:
            d.rectangle((self.right, self.top, self.width, self.bottom - 1), PANEL)
        d.rectangle((self.left, self.top, self.right - 1, paper_end - 1), PAPER)
        im.paste(line.sheet, (ox, oy))
        # All labels use the actual staff ordinates, including percussion and ledger-space gaps.
        centers = [round(oy + c) for c in line.centers]
        if self.multi:
            size = min(37 if self.stack else 19, max(12, round(min(np.diff(centers), default=90) * 0.43)))
            x, w, y0, h = self.meter_x, self.meter_w, self.meter_y, self.meter_h
            for name, y in zip(self.names, centers):
                d.rounded_rectangle((7, y - size + 3, x - 10, y + y0 + h), 2, self.colors[name])
                t = s.tracks[name]
                text(
                    d,
                    x,
                    y - y0 // 2,
                    t.get("meter_name") or t.get("abbr") or t["name"],
                    size,
                    TEXT,
                    True,
                    width=w + 4,
                )
                d.rounded_rectangle((x, y + y0, x + w, y + y0 + h), 2, LINE)
        if nxt is not None:
            d.rectangle((self.left, paper_end + 4, self.right - 1, self.split - 1), PAPER)
            preview = self.lines[nxt]
            py = (paper_end + self.split - preview.sheet.height) // 2
            px = (self.left + self.right - preview.sheet.width) // 2
            im.paste(preview.sheet, (px, py))
            for n, height in zip(self.names, preview.centers):
                t = s.tracks[n]
                text(
                    d,
                    self.meter_x,
                    height + py,
                    t.get("meter_name") or t.get("abbr") or t["name"],
                    size,
                    MUTED,
                    True,
                    width=self.meter_w + 4,
                )
            if nxt <= line.bars[-1]:
                for num in preview.bars:
                    if num < nxt:
                        x1, x2 = self.lines[num].edges
                        ImageDraw.Draw(im, "RGBA").rectangle(
                            (px + x1, py, px + x2 - 4, py + preview.sheet.height), (252, 249, 244, 188)
                        )
            text(d, 26, paper_end + 48, f"次  {nxt} 小節", 32, MINT, True, width=215)
        rolls = {} if self.all else self.roll(im, d, line)
        # A traversed introduction may still appear on the same printed system.
        if origin > 1:
            for num in line.bars:
                if num < origin:
                    x1, x2 = self.lines[num].edges
                    ImageDraw.Draw(im, "RGBA").rectangle(
                        (x1 + ox, oy, x2 + ox - 4, oy + line.sheet.height), (252, 249, 244, 188)
                    )
                    if num in rolls:
                        x1, x2, y1, y2 = rolls[num]
                        ImageDraw.Draw(im, "RGBA").rectangle((x1, y1, x2, y2), (17, 41, 54, 172))
        d.line((0, self.bottom, self.width, self.bottom), LINE, 2)
        starts = sorted(set([1, *s.sections]))
        last = -200
        for n, nxt in zip(starts, starts[1:] + [s.n + 1]):
            x1 = 30 + 1860 * s.sample(s.bars[n].a) / s.cycle()
            x2 = 30 + 1860 * s.sample(s.bars[nxt - 1].b) / s.cycle()
            active = n <= max(i, 1) < nxt
            center = (x1 + x2) / 2
            y = self.bottom + (32 if self.stack else 21)
            d.rounded_rectangle(
                (x1, y, max(x1 + 1, x2 - 4), y + (13 if self.stack else 7)), 3, MINT if active else LINE
            )
            if (center - last >= 52 and x2 - x1 > 18) or active:
                text(
                    d,
                    center,
                    y + (63 if self.stack else 38),
                    s.section_mark(n) or f"{n}",
                    36 if self.stack else 20,
                    TEXT if active else MUTED,
                    True,
                    "mm",
                    max(24, x2 - x1 - 3),
                )
                last = center
        d.line((30, self.height - 6, 1890, self.height - 6), LINE, 3)
        return im, centers, rolls

    def counters(self, d, j, progress, b, bar, t):
        if self.stack:
            top, bot = self.split, self.bottom
            left, mid, right = 40, 954, 1880
            x = (left + mid) // 2
            y = (mid + right) // 2
            cy1 = cy2 = (top + bot) // 2 - 34
            radius = min(303, round((bot - top - 218) * 0.404))
            area = (mid + 32, top + 17, right - 16, bot - 81)
        else:
            top, bot = self.top, self.split
            x = y = (self.width + self.right) // 2
            left, mid, right = self.right + 32, self.right + 32, self.width - 32
            cy1 = round(top + (bot - top) * (0.238 if self.kits else 0.285))
            cy2 = round(top + (bot - top) * 0.705)
            radius = min(152, round((bot - top) * (0.15 if self.kits else 0.185)))
            area = (mid, round(top + 0.59 * (bot - top)), right, bot - 46)
        ended = b < 0
        status = (
            "余韻"
            if ended
            else "予備拍"
            if not b
            else (
                "フェードアウト"
                if self.fade and t >= self.finish - self.fade * RATE
                else f"第{self.s.repeat_from}小節へ"
                if b == self.s.n and self.grid[j][0] < self.laps
                else "終止"
                if b == self.s.n
                else "演奏中"
            )
        )
        head = top + (54 if self.stack else 32)
        text(d, left, head, "メイン", 43 if self.stack else 21, MINT, True)
        text(
            d,
            (mid - 32 if self.stack else right),
            head,
            "余韻" if ended else "予備拍" if b == 0 else f"{bar.unit}分音符 × {bar.beats}",
            33 if self.stack else 17,
            MUTED,
            True,
            "rm",
        )
        current = self.lengths(j)
        ahead = self.lengths(j + 1)
        if not ended:
            length, unit = current
            steps = bar.beats if b else max(1, round(length))
            ring(d, x, cy1, radius, progress, steps, b == 0)
        else:
            text(d, x, cy1, "終止", 48, TEXT, True, "mm")
        if self.kits:
            head = head if self.stack else top + round((bot - top) * 0.464)
            text(d, mid + 32 if self.stack else mid, head, "ドラム", 43 if self.stack else 21, GOLD, True)
            text(
                d,
                right,
                head,
                status,
                34 if self.stack else 19,
                GOLD if self.fade and t >= self.finish - self.fade * RATE else MUTED,
                True,
                "rm",
            )
            if not ended:
                prev = self.lengths(j - 1) or current
                _, edge, look = ring_positions(
                    length, prev[0], ahead[0] if ahead else None, progress * length, unit
                )
                # When the previous subdivision differs use its own wrap-around size.
                if progress * length < prev[1]:
                    edge = max(0, 1 - (prev[1] - progress * length) / prev[0])
                else:
                    edge = 1.0
                nxt = round(ahead[0] / ahead[1]) if ahead else 0
                ring(
                    d,
                    y,
                    cy2,
                    radius,
                    progress,
                    max(1, round(length / unit)),
                    b == 0,
                    (edge, look, self.hit_list(j), self.hit_list(j + 1), nxt),
                )
            else:
                text(d, y, cy2, "余韻", 31, MUTED, True, "mm")
            for i, label in enumerate(["キック", "スネア", "シンバル類", "タム"]):
                if self.stack:
                    xx, yy = left + 181 + i * 449, bot - 70
                    point(d, xx - 46, yy, 13, KIT[i])
                    text(d, xx - 11, yy, label, 37, TEXT, True)
                else:
                    xx = y - 145 + (i % 2) * 181
                    yy = bot - (71 if i < 2 else 32)
                    point(d, xx, yy, 6, KIT[i])
                    text(d, xx + 18, yy, label, 17, TEXT, True)
        else:
            a, u, c, v = area
            if self.stack:
                u += 42
            center = (a + c) // 2
            text(d, a, u, "演奏位置", 39 if self.stack else 19, MINT, True)
            text(d, c, u, status, 34 if self.stack else 19, MUTED, True, "rm")
            line = u + (56 if self.stack else 25)
            d.line((a, line, c, line), LINE, 2)
            q0 = (
                (self.s.bars[b].a + float(self.s.bars[b].length) * progress)
                if b > 0
                else float(self.s.count) * (progress - 1)
            )
            notes = (
                []
                if ended
                else [
                    e
                    for e in self.bybar[b]
                    if e.a <= q0 < e.b and (self.grid[j][0] <= 1 or e.bar >= self.s.repeat_from)
                ]
            )
            note_str = "  ".join(dict.fromkeys(key_name(e.midi) for e in notes))
            next_label = f"第{self.grid[j + 1][1]}小節" if ahead else ("終了" if self.fade else "終止")
            mid_y = round(u + 0.39 * (v - u))
            text(
                d,
                center,
                mid_y,
                note_str or ("–" if ended else "休符" if b else "予備拍"),
                86 if self.stack else 41,
                TEXT,
                True,
                "mm",
                c - a - 20,
            )
            ny = v - (121 if self.stack else 70)
            if not ended:
                text(d, a, ny, "次の小節", 35 if self.stack else 18, MUTED, True)
                text(d, c, ny, next_label, 40 if self.stack else 20, TEXT, True, "rm")
            text(d, a, v - 5, "パート音量", 34 if self.stack else 17, MUTED, True)
            mx, h = (a + 261, 10) if self.stack else (a + 140, 5)
            d.rounded_rectangle((mx, v - 5 - h, c, v - 5 + h), h - 1, LINE)
            level = max((self.level(n, t) for n in self.names), default=0.0)
            if level:
                d.rounded_rectangle((mx, v - 5 - h, mx + (c - mx) * level, v - 5 + h), h - 1, GOLD)

    def level(self, name, sample):
        if self.levels is None:
            return 0.0
        values = self.levels[name]
        return values[min(len(values) - 1, round(sample * self.fps / RATE))]

    def presentation_time(self, index):
        # A paused browser displays the frame containing the requested sample.
        # Show the new measure in that frame without moving the audio seek past its attack.
        a = index * RATE // self.fps
        j = bisect.bisect_right(self.starts, a)
        if j < len(self.starts):
            onset = self.starts[j]
            if onset < self.finish and onset * self.fps < (index + 1) * RATE:
                return onset / RATE
        return index / self.fps

    def frame(self, sec):
        t = min(self.finish - 1, max(0, round(sec * RATE)))
        j = bisect.bisect_right(self.starts, t) - 1
        lap, b, a, end = self.grid[j]
        origin = self.s.repeat_from if lap > 1 else 1
        preview = self.next_sheet(lap, b)
        still, centers, rolls = self.base(b, origin, preview)
        im = still.copy()
        d = ImageDraw.Draw(im)
        i, line, ox, oy, paper_end = self.geometry(b, preview)
        m = self.s.bars[i]
        prog = (t - a) / (end - a)
        elapsed, span = lap_clock(self.s, lap, t)
        if self.stack:
            text(d, 1325, 181, f"{max(lap, 1)}周目の演奏時間", 32, MUTED, True)
            text(d, 1325, 235, clock(elapsed), 46, TEXT, True, width=258)
            text(d, 1880, 235, " /  " + clock(span), 40, MUTED, True, "rm", 280)
        else:
            text(d, 1540, 30, f"{max(lap, 1)}周目の演奏時間", 18, MUTED, True)
            text(d, 1540, 69, clock(elapsed), 30, TEXT, True, width=157)
            text(d, 1880, 70, " /  " + clock(span), 23, MUTED, True, "rm", 160)
        if self.multi:
            x, w, y0, h = self.meter_x, self.meter_w, self.meter_y, self.meter_h
            for name, y in zip(self.names, centers):
                amount = self.level(name, t)
                if amount > 0:
                    d.rounded_rectangle((x, y + y0, x + w * amount, y + y0 + h), 2, self.colors[name])
        pickup = b == 0 and self.s.pick and t >= end + self.s.sample(-self.s.pick)
        if b > 0 or pickup:
            f = prog if b else max(0, 1 - (end - t) / (-self.s.sample(-self.s.pick)))
            tick = f * float(m.length) * DIV
            x = ox + line.x(tick)
            overlay = ImageDraw.Draw(im, "RGBA")
            y1, y2 = self.top + 13, paper_end - 13
            overlay.rectangle((x - 8, y1, x + 8, y2), (10, 168, 149, 39))
            d.line((x, y1, x, y2), "#0A9F8A", 3)
            d.polygon([(x - 9, y1), (x + 9, y1), (x, y1 + 10)], "#058471")
            for start, stop, xx, yy, name, first in line.heads:
                if start <= tick < stop and (lap <= 1 or first >= origin):
                    size = min(
                        15, max(5, line.sheet.width * 0.009), min(np.diff(centers), default=80) * 0.20
                    )
                    xx += ox
                    yy += oy
                    overlay.ellipse(
                        (xx - size, yy - size * 0.8, xx + size, yy + size * 0.8),
                        fill=self.colors[name] + "91",
                        outline="#08685F",
                        width=2,
                    )
            if i in rolls:
                x1, x2, y1, y2 = rolls[i]
                px = x1 + f * (x2 - x1)
                d.line((px, y1, px, y2), TEXT, 3)
                d.polygon([(px - 7, y2), (px + 7, y2), (px, y2 - 9)], TEXT)
        self.counters(d, j, prog, b, m, t)
        loc = (
            0
            if b == 0
            else self.s.cycle()
            if b < 0
            else t - self.s.lead(True) - (lap - 1) * self.s.period()
        )
        point(
            d,
            30 + 1860 * loc / self.s.cycle(),
            self.bottom + (38 if self.stack else 24),
            12 if self.stack else 7,
            GOLD,
        )
        d.line((30, self.height - 6, 30 + 1860 * t / self.finish, self.height - 6), MINT, 3)
        return im


def encode(
    s,
    k,
    xml,
    audio,
    path,
    laps,
    width,
    fps,
    seconds=None,
    height=None,
    fade=2.0,
    master_dir=None,
    reuse_aac=False,
):
    width, height = dimensions(width, height, fps)
    film = Film(s, k, xml, laps, seconds, (width, height), fps, fade=fade)
    film.levels = meters(
        s,
        k,
        laps,
        film.finish,
        fps,
        master=master_dir,
        clean=None if seconds else audio.parent.parent / "audio",
        fade=film.fade,
    )
    duration = film.finish / RATE
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{film.width}x{film.height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(audio),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
        "-vf",
        f"scale={width}:{height}:flags=bicubic",
        "-g",
        str(fps * 2),
    ]
    cmd += ["-c:a", "copy"] if reuse_aac else ["-c:a", "aac", "-b:a", "320k"]
    if film.fade and not reuse_aac:
        length = film.fade
        cmd += ["-af", f"afade=t=out:st={duration - length:.6f}:d={length}"]
    cmd += ["-t", f"{duration:.8f}", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for frame in range(math.ceil(fps * duration - 1.0e-7)):
            proc.stdin.write(film.frame(film.presentation_time(frame)).tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    film.base.cache_clear()
    check(rc == 0, f"video encoder exited {rc}")
    return duration
