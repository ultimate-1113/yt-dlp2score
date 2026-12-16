"""Project printed MusicXML onto video without changing notes, ties or repeat directions."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import io
import re
import xml.etree.ElementTree as ET

import cairosvg
import numpy as np
from PIL import Image
from notation import pages
from song import check, DIV

PAPER = "#FCF9F4"
SHIFT = re.compile(r"translate\(([-.\d]+)[ ,]+([-.\d]+)")


@dataclass
class Measure:
    sheet: Image.Image
    bars: tuple
    centers: list
    edges: tuple
    ticks: list
    heads: list

    def x(self, tick):
        return float(np.interp(tick, *zip(*self.ticks)))


def prepare(s, path, per_page, multi):
    tree = ET.parse(path).getroot()
    if multi:
        for label in tree.findall(".//part-name") + tree.findall(".//part-abbreviation"):
            label.text = " "
    for i, part in enumerate(tree.findall("part")):
        for m in part.findall("measure"):
            b = int(m.get("number"))
            for tag in m.findall("direction/direction-type/rehearsal"):
                if s.section_mark(b):
                    tag.text = s.section_mark(b)
            clock = 0
            for j, el in enumerate(m):
                n = int(el.findtext("duration", "0"))
                if el.tag == "backup":
                    clock -= n
                if el.tag == "forward":
                    clock += n
                if el.tag != "note" or el.find("chord") is not None:
                    continue
                if el.find("rest") is not None:
                    el.set("id", f"Z_{i}_{b}_{j}_{clock}")
                clock += n
            if b > 1 and (b - 1) % per_page == 0:
                m.insert(0, ET.Element("print", {"new-page": "yes"}))
    return tree


def _lines(measure):
    centers, edges = [], []
    for staff in measure.findall("./{*}g[@class='staff']"):
        ys = []
        for line in staff.findall("./{*}path"):
            values = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", line.get("d", ""))]
            if len(values) == 4 and abs(values[1] - values[3]) < 0.1:
                ys.append(values[1])
                edges.extend((values[0], values[2]))
        check(ys, "cannot locate staff lines")
        centers.append((min(ys) + max(ys)) / 2)
    check(edges, "no measure in engraving")
    return centers, (min(edges), max(edges))


def _coordinates(s, b, m, tx, ty, left, right, start):
    anchors, heads = defaultdict(list), defaultdict(list)
    rests = defaultdict(list)
    for node in m.findall(".//{*}g[@class='rest']"):
        glyph = node.find("./{*}use")
        if glyph is None or not node.get("id", "").startswith("Z_"):
            continue
        tr = SHIFT.search(glyph.get("transform", ""))
        if tr:
            rests[int(node.get("id").rsplit("_", 1)[1])].append(tx(float(tr[1]) + 90))
    for node in m.findall(".//{*}g[@class='note']"):
        glyph = node.find("./{*}g[@class='notehead']/{*}use")
        name = node.get("id", "")
        if glyph is None or not name.startswith("N_"):
            continue
        tr = SHIFT.search(glyph.get("transform", ""))
        if not tr:
            continue
        note, _, tick = name[2:].rsplit("_", 2)
        tick = int(tick)
        x, y = tx(float(tr[1]) + 110), ty(float(tr[2]))
        anchors[tick].append(x)
        if note in s.byid:
            r = s.byid[note]
            end = int((min(s.bars[b].b, r.b) - s.bars[b].a) * DIV)
            if heads[note]:
                heads[note][-1][1] = tick
            heads[note].append([tick, end, x, y, r.track, r.bar])
    length = int(s.bars[b].length * DIV)
    origin = left + min((right - left) * 0.45, tx(1510 if start else 90) - tx(0))
    pos = {0: origin, length: right}
    pos.update({n: float(np.median(xx)) for n, xx in rests.items() if n < length})
    pos.update({n: float(np.median(xx)) for n, xx in anchors.items() if n < length})
    # Full-bar rests and cross-voice spacing are weak anchors. Keep motion monotone.
    good = [(length, right)]
    for n, x in sorted(pos.items(), reverse=True):
        if n == length:
            continue
        if x < good[-1][1] and x >= left:
            good.append((n, x))
        elif n == 0:
            good.append((0, left))
    return good[::-1], [p for group in heads.values() for p in group]


def engrave(s, k, path, box, laps, portrait=False):
    count = len(s.members(k))
    per_page = int(s.cfg.get("screen_bars", 4 if count >= 7 else 1 if portrait else 2))
    check(1 <= per_page <= 8, "screen_bars must be 1 to 8")
    tree = prepare(s, path, per_page, count > 1)
    # Fail loudly if a caller passed a one-pass file for a loop movie or vice versa.
    for p in tree.findall("part"):
        got = [
            (int(m.get("number")), r.get("direction"), int(r.get("times", "2")))
            for m in p.findall("measure")
            for r in m.findall("barline/repeat")
        ]
        want = [(s.repeat_from, "forward", 2), (s.n, "backward", laps)] if laps > 1 else []
        check(got == want, f"movie needs the matching repeat score: {Path(path).name}")
    check(len(tree.findall("part")) == count, "wrong score for movie")
    maxw, maxh = box
    width = int(
        max(
            1020 if per_page == 1 else 1440 + max(0, per_page - 2) * 310,
            min(4900, (count * 162 + 260) * maxw / maxh),
        )
    )
    if count == 1 and s.kit(k):
        width = max(width, 1230 if per_page == 1 else 1710)
    ix = iter(s.order)
    result = {}
    for svg in pages(
        path, width=width, height=max(4400, 320 * count), screen=(tree, 8 if count > 6 else 10)
    ):
        root = ET.fromstring(svg)
        w, h = map(float, root.find(".//{*}svg").get("viewBox").split()[2:])
        dx, dy = map(
            float, SHIFT.search(root.find(".//{*}g[@class='page-margin']").get("transform")).groups()
        )
        systems = root.findall(".//{*}g[@class='system']")
        check(len(systems) == 1, "multiple systems in one frame, reduce screen_bars")
        measures = systems[0].findall("./{*}g[@class='measure']")
        numbers = tuple(next(ix) for _ in measures)
        sw = max(1, round(min(maxw, maxh * w / h)))
        png = cairosvg.svg2png(bytestring=svg.encode(), output_width=sw * 2, background_color=PAPER)
        im = Image.open(io.BytesIO(png)).convert("RGB")
        sh = round(im.height / 2)
        sheet = im.resize((sw, sh), Image.Resampling.LANCZOS)
        tx = lambda x: (x + dx) * sw / w
        ty = lambda y: (y + dy) * sh / h
        for b, m in zip(numbers, measures):
            centers, edges = _lines(m)
            centers = [ty(y) for y in centers]
            left, right = map(tx, edges)
            check(
                len(centers) == count
                and 0 < centers[0] <= centers[-1] < sh
                and 0 <= left < right <= sw + 1,
                f"staff bounds at m.{b}, reduce screen_bars",
            )
            ticks, heads = _coordinates(s, b, m, tx, ty, left, right, b == numbers[0])
            result[b] = Measure(sheet, numbers, centers, (left, right), ticks, heads)
    check(sorted(result) == s.order, "missing engraved bars")
    return result
