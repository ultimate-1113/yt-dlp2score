"""Frame-accurate score video with percussion lookahead and an independent main beat."""

import bisect, math
from song import RATE, check, DIV
from mix import sequences
import subprocess, re, shutil, io, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import xml.etree.ElementTree as ET
from notation import pages, XHEAD
import cairosvg
from functools import lru_cache

BG = "#0B1824"
PANEL = "#142839"
LINE = "#284355"
TEXT = "#F4F8FB"
MUTED = "#ACC1D0"
MINT = "#55DDC3"
CORAL = "#FFA17B"
GOLD = "#FBD27A"
KIT = [CORAL, "#86BBFF", GOLD, "#BAA3FF"]


def fontpath(lang, bold):
    if lang and os.getenv("Y2S_FONT"):
        return os.environ["Y2S_FONT"]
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
    d.text((x, y), label, font=f, fill=c, anchor=a)


def point(d, x, y, r, color):
    d.ellipse((x - r, y - r, x + r, y + r), fill=color)


def clock(t):
    sec = int(t)
    return f"{sec // 60}:{sec % 60:02d}"


def score_systems(s, path, width):
    """Read staff lines and notehead coordinates out of the same engraving as the PDF."""
    ix = iter(s.order)
    data = {}
    for svg in pages(
        path, width=2500 if len(s.tracks) > 5 and path.stem == "ensemble" else 1980, height=4100
    ):
        root = ET.fromstring(svg)
        inner = root.find(".//{*}svg")
        overall = float(inner.attrib["viewBox"].split()[2])
        groups = []
        for sys in root.findall(".//{*}g[@class='system']"):
            bars = []
            for mea in sys.findall("./{*}g[@class='measure']"):
                j = next(ix)
                paths = [
                    p.attrib["d"]
                    for staff in mea.findall("./{*}g[@class='staff']")
                    for p in staff.findall("./{*}path")
                    if "d" in p.attrib
                ]
                lines = [list(map(float, re.findall(r"-?\d+(?:\.\d+)?", p))) for p in paths]
                lines = [p for p in lines if len(p) == 4 and abs(p[1] - p[3]) < 0.1]
                check(lines, "cannot find horizontal staff lines, check the Verovio version")
                x1, y1 = min(v[0] for v in lines), min(v[1] for v in lines)
                x2, y2 = max(v[2] for v in lines), max(v[1] for v in lines)
                ticks = defaultdict_list()
                for nt in mea.findall(".//{*}g[@class='note']"):
                    head = nt.find("./{*}g[@class='notehead']/{*}use")
                    if head is None or not nt.get("id", "").startswith("N_"):
                        continue
                    coord = re.search(r"translate\(([-.\d]+)", head.get("transform", ""))
                    if coord:
                        ticks[int(nt.get("id").rsplit("_", 1)[1])].append(float(coord[1]) + 110)
                xy = {int(s.bars[j].length * DIV): x2, 0: x1 + 70}
                xy.update({t: float(np.median(xs)) for t, xs in ticks.items()})
                bars.append((j, y1, y2, x1, x2, sorted(xy.items())))
            if bars:
                groups.append(bars)
        buf = cairosvg.svg2png(bytestring=svg.encode(), output_width=width * 2, background_color="#ffffff")
        page = Image.open(io.BytesIO(buf)).convert("RGB")
        r = page.width / overall
        for i, items in enumerate(groups):
            y1 = min(b[1] for b in items)
            y2 = max(b[2] for b in items)
            top = 0 if i == 0 else int((0.5 * (max(b[2] for b in groups[i - 1]) + y1) + 500) * r)
            bottom = (
                page.height
                if i + 1 == len(groups)
                else int((0.5 * (min(b[1] for b in groups[i + 1]) + y2) + 500) * r)
            )
            sheet = page.crop((0, top, page.width, bottom))
            sheet.thumbnail((width, 472), Image.Resampling.LANCZOS)
            p = sheet.width / overall
            for j, y1b, y2b, x1, x2, xy in items:
                data[j] = (
                    sheet,
                    [(x + 500) * p for x in (x1, x2)],
                    [(t, (x + 500) * p) for t, x in xy],
                    [(y + 500) * p - top * sheet.width / page.width for y in (y1b, y2b)],
                )
    check(sorted(data) == s.order, "missing measures in engraving")
    return data


def defaultdict_list():
    from collections import defaultdict

    return defaultdict(list)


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


def circular(
    d, x, y, r, label, length, previous, upcoming, elapsed, unit, hits, after, nextbar, kit=False, pre=False
):
    frac, edge, look = ring_positions(length, previous, upcoming, elapsed, unit)
    steps = max(1, round(length / unit))
    count = min(steps, 1 + int(elapsed / unit + 1.0e-6))
    color = GOLD if pre else CORAL if kit else MINT

    def pt(f, R):
        return x + math.sin(math.tau * f) * R, y - math.cos(math.tau * f) * R

    def circle(r, color, width=2):
        d.ellipse((x - r, y - r, x + r, y + r), outline=color, width=width)

    circle(r, LINE, 3)
    if kit:
        for j in range(4):
            circle(r - 10 - 10 * j, LINE, 1)
        if look > 0:
            d.arc((x - r, y - r, x + r, y + r), -90, look * 360 - 90, fill=MINT, width=3)
    text(d, x, y - r - 44, label, 17, MUTED, True, "mm")

    def grid(n, begin, end, pale=False):
        for j in range(n):
            a = j / n
            if not begin - 1.0e-7 <= a <= end + 1.0e-7:
                continue
            here = not pale and j == count - 1
            shade = MINT if pale else color if here else TEXT
            d.line((pt(a, r - 5), pt(a, r + 1)), fill=shade, width=2)
            at = pt(a, r + 15)
            text(d, *at, n - j if pre and not pale else j + 1, 15 if n < 13 else 13, shade, here, "mm")

    grid(steps, frac if kit else 0, edge if kit else 1.0)
    if kit and upcoming and look >= 0:
        grid(round(upcoming / unit), 0, look, True)
    if kit:
        for group, front in ((hits, True), (after, False)):
            for f, p in group:
                if not (frac - 1.0e-6 <= f <= edge + 1.0e-6 if front else f <= look + 1.0e-6):
                    continue
                near = front and abs(f - frac) < 1.0e-5
                loc = pt(f, r - 10 - lane(p) * 10)
                point(d, *loc, 6 if near else 5, WHITE if near else KIT[lane(p)])
                if not front:
                    point(d, *loc, 2.7, PANEL)
        if nextbar:
            text(d, x, y - 35, f"NEXT {nextbar:02}", 12, MINT, True, "mm")
    d.line((pt(frac, r - 48), pt(frac, r)), TEXT, 2)
    point(d, *pt(frac, r), 5, color)
    text(d, x, y - 1, steps - count + 1 if pre else count, 39, color, True, "mm")
    text(d, x, y + 29, "COUNT IN" if pre else f"of {steps}", 13, MUTED, False, "mm")


WHITE = "#FFFFFF"


class Film:
    def __init__(self, s, k, xml, laps, seconds=None):
        self.s = s
        self.k = k
        self.laps = laps
        self.all = k == "ensemble"
        self.events = s.notes if self.all else s.parts[k]
        self.kits = any(s.kit(a) for a in s.tracks) if self.all else s.kit(k)
        self.showscore = self.all or not self.kits
        self.lines = score_systems(s, xml, 1180)
        self.sheet_text = s.title
        self.part = "Ensemble" if self.all else s.tracks[k]["name"]
        self.grid = list(sequences(s, laps))
        self.starts = [a[2] for a in self.grid]
        self.finish = self.grid[-1][3] if seconds is None else round(seconds * RATE)
        self.hits = defaultdict_list()
        for e in self.events:
            if s.kit(e.track):
                self.hits[e.bar].append((float(e.at / s.bars[e.bar].length), e.midi))
        self.names = [k] if not self.all else list(s.tracks)

    def barlength(self, j):
        if not 0 <= j < len(self.grid):
            return None
        b = self.grid[j][1]
        return float(self.s.bars[b].length) if b > 0 else float(self.s.count) if b == 0 else None

    @lru_cache(8)
    def base(self, b):
        s = self.s
        main = b if b >= 1 else (0 if b == 0 and s.pick else 1 if b == 0 else s.n)
        bar = s.bars[main]
        im = Image.new("RGB", (1600, 900), BG)
        d = ImageDraw.Draw(im)
        text(d, 38, 34, "PLAY ALONG    /    " + self.part, 18, MINT, True, width=745)
        text(d, 36, 78, self.sheet_text, 35, TEXT, True, width=738)
        header = [
            "COUNT IN" if b == 0 else "END" if b < 0 else f"{b:02} / {s.n:02}",
            bar.meter,
            f"{bar.bpm:g}",
        ]
        for xx, label, v in zip([825, 1010, 1170], ["BAR", "METER", "BPM"], header):
            text(d, xx, 34, label, 14, MUTED, True)
            text(d, xx, 75, v, 26, TEXT, True)
        d.rounded_rectangle((30, 123, 1240, 627), radius=16, fill="#FFFFFF")
        sheet, edges, coords, y = self.lines[main]
        ox = 635 - sheet.width // 2
        oy = 375 - sheet.height // 2
        im.paste(sheet, (ox, oy))
        if b >= 0 or b == 0 and s.pick:
            d.rounded_rectangle((ox + edges[0], 610, ox + edges[1], 616), 3, fill="#14A38D")
        d.rounded_rectangle((1260, 123, 1570, 826), radius=16, fill=PANEL)
        d.rounded_rectangle((30, 645, 1240, 826), radius=14, fill=PANEL)
        text(d, 55, 674, "ATTACKS" if self.kits and not self.showscore else "SCORE EVENTS", 15, MUTED, True)
        if b > 0:
            for at in range(bar.beats + 1):
                x = 55 + 1157 * at / bar.beats
                d.line((x, 701, x, 802), LINE, 2)
            pitches = [e.midi for e in self.events if e.a < bar.b and e.hold > bar.a]
            lo = min(pitches or [48])
            hi = max(pitches or [72])
            for e in self.events:
                first = max(bar.a, e.a)
                last = min(bar.b, e.b)
                if last <= first:
                    continue
                x1 = 55 + 1157 * float((first - bar.a) / bar.length)
                x2 = 55 + 1157 * float((last - bar.a) / bar.length)
                if s.kit(e.track) and not self.showscore:
                    y0 = 711 + lane(e.midi) * 26
                else:
                    y0 = 794 - 82 * ((e.midi - lo) / max(1, hi - lo) if hi > lo else 0.5)
                color = (
                    KIT[lane(e.midi)]
                    if s.kit(e.track)
                    else (MINT, "#9FC0FC", "#C4A6F5", GOLD, "#64C4DE")[self.names.index(e.track) % 5]
                )
                d.rounded_rectangle((x1, y0 - 3, max(x2 - 2, x1 + 3), y0 + 3), 3, fill=color)
            sec = s.cfg.get("sections", {})
            key = max((int(num) for num in sec if int(num) <= b), default=None)
            if key:
                text(d, 1210, 674, sec[str(key)], 17, MINT, True, "rm")
        else:
            text(d, 635, 741, "Count in" if b == 0 else "End", 30, TEXT, True, "mm")
        if self.kits:
            for j, name in enumerate(["Kick", "Snare", "Cymbal", "Other"]):
                xx = 1288 + (j % 2) * 138
                yy = 771 + (j // 2) * 29
                point(d, xx, yy, 5, KIT[j])
                text(d, xx + 13, yy, name, 14)
        return im, main, ox, oy

    def frame(self, sec):
        smp = min(self.finish - 1, round(sec * RATE))
        j = bisect.bisect_right(self.starts, smp) - 1
        lap, b, a, c = self.grid[j]
        still, main, ox, oy = self.base(b)
        im = still.copy()
        d = ImageDraw.Draw(im)
        s = self.s
        text(d, 1340, 34, "TIME     /     PASS " + str(max(1, lap)), 14, MUTED, True)
        text(d, 1340, 75, clock(sec) + " / " + clock(self.finish / RATE), 24, TEXT, True)
        prog = min(1.0, (smp - a) / (c - a))
        m = s.bars[main]
        if b > 0 or b == 0 and s.pick and prog >= 1.0 - float(s.pick / s.count):
            sheet, edges, coords, ys = self.lines[main]
            t = (
                float(m.length) * DIV * prog
                if b
                else (prog * float(s.count) - float(s.count - s.pick)) * DIV
            )
            px = ox + np.interp(t, *zip(*coords))
            overlay = ImageDraw.Draw(im, "RGBA")
            overlay.rectangle(
                (px - 6, max(134, oy + ys[0] - 24), px + 6, min(603, oy + ys[1] + 24)),
                fill=(27, 186, 153, 65),
            )
            d.line((px, max(134, oy + ys[0] - 24), px, min(603, oy + ys[1] + 24)), fill="#138F77", width=2)
        if b > 0:
            px = 55 + 1157 * prog
            d.line((px, 693, px, 807), TEXT, width=2)
        if b >= 0:
            cur = self.barlength(j)
            prev = self.barlength(j - 1) or cur
            nxt = self.barlength(j + 1)
            if nxt and self.grid[j + 1][2] >= self.finish:
                nxt = None
            nbar = self.grid[j + 1][1] if nxt else None
            if self.showscore:
                circular(
                    d,
                    1415,
                    301 if self.kits else 468,
                    102 if self.kits else 119,
                    "MAIN",
                    cur,
                    prev,
                    None,
                    cur * prog,
                    1.0 if b == 0 else float(m.main),
                    [],
                    [],
                    None,
                    pre=b == 0,
                )
            if self.kits:
                stride = min(0.5, float(m.main)) if b else 0.5
                circular(
                    d,
                    1415,
                    603 if self.showscore else 461,
                    103 if self.showscore else 119,
                    "DRUMS",
                    cur,
                    prev,
                    nxt,
                    cur * prog,
                    stride,
                    self.hits[b] if b else [],
                    self.hits.get(nbar, []),
                    nbar,
                    kit=True,
                    pre=b == 0,
                )
        else:
            text(d, 1415, 472, "END", 36, MINT, True, "mm")
        d.rounded_rectangle((31, 857, 1568, 865), 4, fill=LINE)
        d.rounded_rectangle((31, 857, 31 + max(6, 1537 * smp / self.finish), 865), 4, fill=MINT)
        return im


def encode(s, k, xml, audio, path, laps, width, fps, seconds=None):
    check(
        width % 32 == 0 and 640 <= width <= 3840 and 12 <= fps <= 60, "16:9 width multiple of 32, 12–60 fps"
    )
    film = Film(s, k, xml, laps, seconds)
    duration = film.finish / RATE
    height = width * 9 // 16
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
        "1600x900",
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
        "-c:a",
        "aac",
        "-b:a",
        "192k",
    ]
    if seconds:
        length = min(2.0, duration / 10)
        cmd += ["-af", f"afade=t=out:st={duration - length:.6f}:d={length}"]
    cmd += ["-t", f"{duration:.8f}", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for frame in range(math.ceil(fps * duration - 1.0e-7)):
            proc.stdin.write(film.frame(frame / fps).tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    check(rc == 0, f"video encoder exited {rc}")
    return duration
