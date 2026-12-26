"""MusicXML, printable PDF, MIDI. Never use a quantized MIDI as the audio clock."""

import math, struct
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
import re
from song import check, Q, DIV, PPQ


def tag(parent, node, text=None, **attrs):
    el = ET.SubElement(parent, node, {a.replace("_", "-"): str(v) for a, v in attrs.items()})
    if text is not None:
        el.text = str(text)
    return el


D = {
    35: ("F", 4, "Kick"),
    36: ("F", 4, "Kick"),
    37: ("C", 5, "Side stick"),
    38: ("C", 5, "Snare"),
    39: ("A", 4, "Claps"),
    40: ("C", 5, "Snare"),
    41: ("A", 4, "Floor tom"),
    42: ("G", 5, "Closed hi-hat"),
    43: ("A", 4, "Floor tom"),
    44: ("D", 4, "Pedal hi-hat"),
    45: ("B", 4, "Low tom"),
    46: ("G", 5, "Open hi-hat"),
    47: ("D", 5, "Mid tom"),
    48: ("E", 5, "High tom"),
    49: ("A", 5, "Crash"),
    50: ("F", 5, "High tom"),
    51: ("F", 5, "Ride"),
    52: ("A", 5, "China"),
    53: ("F", 5, "Ride bell"),
    54: ("D", 5, "Tambourine"),
    55: ("A", 5, "Splash"),
    56: ("B", 5, "Cowbell"),
    57: ("A", 5, "Crash 2"),
    59: ("F", 5, "Ride 2"),
}
XHEAD = {42, 44, 46, 49, 51, 52, 53, 55, 57, 59}
CLEFS = {
    "percussion": ("percussion", 2),
    "treble": ("G", 2),
    "bass": ("F", 4),
    "tenor": ("C", 4),
    "alto": ("C", 3),
    "treble8vb": ("G", 2),
}


def pitch(p, key, offset=0):
    name = ("C Db D Eb E F Gb G Ab A Bb B" if key < 0 else "C C# D D# E F F# G G# A A# B").split()[p % 12]
    if key >= 4 and p % 12 == 10:
        name = "A#"
    if key >= 6 and p % 12 == 5:
        name = "E#"
    if key <= -6 and p % 12 == 11:
        name = "Cb"
        offset += 1
    return (name[0], 1 if "#" in name else -1 if "b" in name else 0, p // 12 - 1 + offset)


def lengths():
    ans = []
    for num, title in enumerate(("whole", "half", "quarter", "eighth", "16th", "32nd", "64th")):
        a = DIV * 4 // (2**num)
        ans.append((a, title, False, False))
        if a % 2 == 0:
            ans.append((a * 3 // 2, title, True, False))
        if num >= 1:
            ans.append((a * 2 // 3, title, False, True))
    return sorted(ans, reverse=True)


VALUES = lengths()


def split(start, stop):
    """Split at regular and triplet boundaries. Grid is 48 ticks per quarter."""
    while start < stop:
        room = stop - start
        trip = start % 3 != 0 or (stop % 3 != 0 and room <= DIV)
        # Use standard rests/notes for complete beats, tie across syncopations.
        if start % DIV and room > DIV - start % DIV:
            room = DIV - start % DIV
        elif not start % DIV and room > DIV and room % 3:
            room -= room % DIV
        opts = [v for v in VALUES if v[0] <= room and v[3] == trip and room - v[0] != 1]
        if not opts:
            opts = [v for v in VALUES if v[0] <= room and room - v[0] != 1]
        if not opts:
            raise ValueError("Cannot engrave a 1/48-quarter sliver. Align the tuplet group.")
        item = opts[0]
        yield start, item
        start += item[0]


def streams(s, track, m, lane):
    groups = defaultdict(list)
    for e in s.parts[track]:
        if e.lane == lane and max(e.a, m.a) < min(e.b, m.b):
            groups[int((max(m.a, e.a) - m.a) * DIV), int((min(m.b, e.b) - m.a) * DIV)].append(e)
    cur = 0
    length = int(m.length * DIV)
    if not groups:
        yield 0, (length, "measure", False, False), []
        return
    for (a, b), events in sorted(groups.items()):
        check(a >= cur, "overlapping notes")
        if a > cur:
            for x, v in split(cur, a):
                yield x, v, []
        for x, v in split(a, b):
            yield x, v, events
        cur = b
    for x, v in split(cur, length):
        yield x, v, []


def directions(s, m, me, track, first):
    if first and (m.n == s.order[0] or (m.n > 1 and s.bars[m.n - 1].bpm != m.bpm)):
        direction = tag(me, "direction", placement="above")
        met = tag(tag(direction, "direction-type"), "metronome")
        tag(met, "beat-unit", "quarter")
        tag(met, "per-minute", f"{m.bpm:g}")
        tag(direction, "sound", tempo=f"{m.bpm:g}")
    if first and str(m.n) in s.cfg.get("sections", {}):
        d = tag(me, "direction", placement="above")
        mark = s.section_mark(m.n)
        # A long or mixed-script rehearsal box can cross the text in a Cairo PDF.
        tag(tag(d, "direction-type"), "rehearsal" if mark.isascii() and len(mark) <= 3 else "words", mark)
    for a, b in s.pedals[track]:
        for loc, name in ((a, "start"), (b, "stop")):
            if m.a <= loc < m.b if name == "start" else m.a < loc <= m.b:
                d = tag(me, "direction", placement="below")
                tag(tag(d, "direction-type"), "pedal", type=name, line="yes", sign="no")
                tag(d, "offset", round((loc - m.a) * DIV))


def parts(s, keys):
    return {k: ("P" + str(n), s.tracks[k], s.kit(k)) for n, k in enumerate(keys, 1)}


def draw_notes(s, m, me, track, part, options, kit, lane):
    items = list(streams(s, track, m, lane))
    key = int(s.cfg.get("fifths", 0))
    check(-7 <= key <= 7, "key signature")
    for i, (x, info, events) in enumerate(items):
        ticks, name, dot, trip = info
        for j, e in enumerate(events or [None]):
            at = m.a + Q(x, DIV)
            last = at + Q(ticks, DIV)
            attrs = {"id": f"N_{e.id}_{m.n}_{x}"} if e else {}
            n = tag(me, "note", **attrs)
            if j:
                tag(n, "chord")
            if not e:
                tag(n, "rest", **({"measure": "yes"} if name == "measure" else {}))
            elif kit:
                step, octave, title = D.get(e.midi, ("B", 4, "GM " + str(e.midi)))
                p = tag(n, "unpitched")
                tag(p, "display-step", step)
                tag(p, "display-octave", octave)
            else:
                step, alter, octave = pitch(e.midi, key, int(options.get("clef") == "treble8vb"))
                p = tag(n, "pitch")
                tag(p, "step", step)
                if alter:
                    tag(p, "alter", alter)
                tag(p, "octave", octave)
            tag(n, "duration", ticks)
            ties = []
            if e:
                if e.a < at:
                    ties.append("stop")
                if e.b > last:
                    ties.append("start")
                for a in ties:
                    tag(n, "tie", type=a)
                if kit:
                    tag(n, "instrument", id=part + "-I" + str(e.midi))
            tag(n, "voice", lane)
            if name != "measure":
                tag(n, "type", name)
            if dot:
                tag(n, "dot")
            if trip:
                tm = tag(n, "time-modification")
                tag(tm, "actual-notes", 3)
                tag(tm, "normal-notes", 2)
            if kit and e and e.midi in XHEAD:
                tag(n, "notehead", "x")
            trip_start = trip and not j and (not i or not items[i - 1][1][3] or x % DIV == 0)
            trip_end = (
                trip and not j and (i == len(items) - 1 or not items[i + 1][1][3] or (x + ticks) % DIV == 0)
            )
            art = e.art if e and at == e.a else ""
            if ties or art or trip_start or trip_end or (kit and e and e.midi == 46):
                ns = tag(n, "notations")
                for t in ties:
                    tag(ns, "tied", type=t)
                if trip_start:
                    tag(ns, "tuplet", type="start", bracket="yes", number=1)
                if trip_end:
                    tag(ns, "tuplet", type="stop", number=1)
                if art in ["accent", "marcato", "tenuto", "staccato"]:
                    tag(tag(ns, "articulations"), "strong-accent" if art == "marcato" else art)
                if art == "roll":
                    tag(tag(ns, "ornaments"), "tremolo", 3, type="single")
                if kit and e and e.midi == 46:
                    tag(tag(ns, "technical"), "open-string")
            if e and e.lyric and at == e.a:
                tag(tag(n, "lyric"), "text", e.lyric)


def score_dir(laps, editions):
    if laps == 1:
        return "score"
    first = min((n for n in editions if n > 1), default=2)
    return "repeat" if laps == first else f"repeat-{laps}x"


def repeat_count(repeat):
    return 2 if repeat is True else int(repeat or 1)


def xml(s, keys, path, repeat=False, cut=None):
    count = repeat_count(repeat)
    repeat = count > 1
    root = ET.Element("score-partwise", version="4.0")
    tag(tag(root, "work"), "work-title", s.title)
    label = s.labels.get(Path(path).stem, s.tracks[keys[0]]["name"] if len(keys) == 1 else "")
    tag(
        root,
        "movement-title",
        s.title if not label or Path(path).stem == "ensemble" else s.title + " — " + label,
    )
    pl = tag(root, "part-list")
    channels = iter(i for i in range(1, 17) if i != 10)
    plist = parts(s, keys)
    for k, (pid, opts, kit) in plist.items():
        sp = tag(pl, "score-part", id=pid)
        tag(sp, "part-name", opts["name"])
        tag(sp, "part-abbreviation", opts.get("abbr", opts["name"][:6]))
        instruments = sorted({e.midi for e in s.parts[k]}) if kit else [1]
        for num in instruments:
            ins = tag(sp, "score-instrument", id=f"{pid}-I{num}")
            tag(ins, "instrument-name", D.get(num, ("B", 4, "GM " + str(num)))[2] if kit else opts["name"])
        for num in instruments:
            u = tag(sp, "midi-instrument", id=f"{pid}-I{num}")
            tag(u, "midi-channel", 10 if kit else next(channels))
            tag(u, "midi-program", int(opts.get("program", 0)) + 1)
            if kit:
                tag(u, "midi-unpitched", num + 1)
    for k, (pid, opts, kit) in plist.items():
        pt = tag(root, "part", id=pid)
        lanes = sorted({r.lane for r in s.parts[k]}) or [1]
        prev = None
        for j in s.order:
            m = s.bars[j]
            me = tag(pt, "measure", number=j, **({"implicit": "yes"} if j == 0 else {}))
            if prev != m.meter:
                a = tag(me, "attributes")
                if prev is None:
                    tag(a, "divisions", DIV)
                    if not kit:
                        tag(tag(a, "key"), "fifths", s.cfg.get("fifths", 0))
                time = tag(a, "time")
                tag(time, "beats", m.beats)
                tag(time, "beat-type", m.unit)
                if prev is None:
                    clef = "percussion" if kit else opts.get("clef", "treble")
                    sign, line = CLEFS[clef]
                    c = tag(a, "clef")
                    tag(c, "sign", sign)
                    tag(c, "line", line)
                    if clef == "treble8vb":
                        tag(c, "clef-octave-change", -1)
                prev = m.meter
            if repeat and j == s.repeat_from:
                l = tag(me, "barline", location="left")
                tag(l, "bar-style", "heavy-light")
                tag(l, "repeat", direction="forward")
            directions(s, m, me, k, k == keys[0])
            if k == keys[0]:
                words = []
                if repeat and j == s.repeat_from:
                    words.append(f"Play {count}x")
                if repeat and j == s.n:
                    finish = (
                        ("last: fade" if len(cut) < 3 or cut[2] else "last: stop")
                        if cut
                        else f"{count}. Fine"
                    )
                    words.append(f"To m. {s.repeat_from} / " + finish)
                if cut and j == cut[0]:
                    words.append(
                        f"Pass {count}: end of m. {j}"
                        if cut[1] is None
                        else f"Pass {count} ends at beat {cut[1]:.2f}"
                    )
                for text in words:
                    tag(
                        tag(tag(me, "direction", placement="above"), "direction-type"),
                        "words",
                        text,
                        font_size="10",
                        font_weight="bold",
                    )
            for i, lane in enumerate(lanes):
                if i:
                    tag(tag(me, "backup"), "duration", int(m.length * DIV))
                draw_notes(s, m, me, k, pid, opts, kit, lane)
            if j == s.n:
                z = tag(me, "barline", location="right")
                tag(z, "bar-style", "light-heavy")
                if repeat:
                    tag(z, "repeat", direction="backward", times=count)
    ET.indent(root)
    Path(path).write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8") + b"\n"
    )


def variable(n):
    check(n >= 0, "negative MIDI delta")
    data = [n & 127]
    n >>= 7
    while n:
        data.append(128 | (n & 127))
        n >>= 7
    return bytes(reversed(data))


def meta(code, b):
    return bytes([255, code]) + variable(len(b)) + b


def miditrack(events, stop):
    prev = 0
    block = bytearray()
    for tick, priority, ev in sorted(events):
        block.extend(variable(tick - prev))
        block.extend(ev)
        prev = tick
    block.extend(variable(stop - prev))
    block.extend(meta(47, b""))
    return b"MTrk" + struct.pack(">L", len(block)) + block


def midi(s, keys, path, laps=1):
    def ticks(x):
        return int((s.pick + x) * PPQ)

    stop = ticks(s.end + (laps - 1) * s.loop_q)
    channels = iter(i for i in range(16) if i != 9)
    tracks = []
    timing = [(0, -1, meta(3, s.title.encode()))]
    lastm = lastb = None
    for lap in range(laps):
        for j in s.order:
            if lap and j < s.repeat_from:
                continue
            m = s.bars[j]
            pos = ticks(lap * s.loop_q + m.a)
            if m.bpm != lastb:
                timing.append((pos, 0, meta(81, round(60000000 / m.bpm).to_bytes(3, "big"))))
                lastb = m.bpm
            if m.meter != lastm:
                timing.append((pos, 1, meta(88, bytes([m.beats, int(math.log2(m.unit)), 24, 8]))))
                lastm = m.meter
            if j == (s.repeat_from if lap else 1):
                timing.append((pos, 2, meta(6, f"Pass {lap + 1}".encode())))
    tracks.append(miditrack(timing, stop))
    for k in keys:
        c = 9 if s.kit(k) else next(channels)
        t = s.tracks[k]
        events = [
            (0, -5, meta(3, t["name"].encode())),
            (0, -4, bytes([192 + c, int(t.get("program", 0))])),
            (0, -3, bytes([176 + c, 10, round((float(t.get("pan", 0)) + 1) * 63.5)])),
        ]
        for lap in range(laps):

            def at(q0):
                return ticks(q0 + s.loop_q * lap)

            for r in s.parts[k]:
                if lap and r.bar < s.repeat_from:
                    continue
                events.append((at(r.a), 4, bytes([144 + c, r.midi, r.vel])))
                events.append((at(r.b), 0, bytes([128 + c, r.midi, 0])))
                if r.lyric:
                    events.append((at(r.a), 3, meta(5, r.lyric.encode())))
            for a, b in s.pedals[k]:
                if lap and b <= s.return_q:
                    continue
                events.append((at(max(a, s.return_q) if lap else a), 2, bytes([176 + c, 64, 127])))
                events.append((at(b), 1, bytes([176 + c, 64, 0])))
        tracks.append(miditrack(events, stop))
    Path(path).write_bytes(b"MThd" + struct.pack(">LHHH", 6, 1, len(tracks), PPQ) + b"".join(tracks))


def direction_spacing(svg):
    """Keep generated numbers clear of direction text. Notes and timing anchors stay in place."""
    directions = [
        (int(x), int(y)) for x, y in re.findall(r'class="dir">\s*<text x="(-?\d+)" y="(-?\d+)"', svg)
    ]

    def move_number(m):
        x, y = int(m[2]), int(m[3])
        if x > 1150 and any(0 <= dx - x < 490 and abs(dy - y) < 380 for dx, dy in directions):
            return m[1] + f'{x}" y="{y}" text-anchor="end"'
        return m[0]

    return re.sub(
        r'(class="mNum autogenerated">\s*<text x=")(-?\d+)" y="(-?\d+)" text-anchor="middle"',
        move_number,
        svg,
    )


def pages(file, width=2100, height=2970, screen=None, keep_staves=False):
    import verovio

    tk = verovio.toolkit()
    tk.setOptions(
        {
            "header": "none",
            "footer": "none",
            "pageWidth": width,
            "pageHeight": height,
            "scale": 40,
            "svgViewBox": True,
            "pageMarginLeft": 50,
            "pageMarginRight": 50,
            "pageMarginTop": 65,
            "pageMarginBottom": 65,
            "adjustPageHeight": True,
            "xmlIdSeed": 7,
            "spacingStaff": 9,
            "spacingSystem": 10,
            # The top staff may rest through the final return direction.
            "condenseNotLastSystem": True,
            "condense": "none" if screen or keep_staves else "auto",
            "mnumInterval": 1,
        }
    )
    if screen:
        tree, staff_gap = screen
        tk.setOptions(
            {
                "breaks": "encoded",
                "spacingStaff": staff_gap,
                "minLastJustification": 0.0,
                "spacingLinear": 0.27,
                "spacingNonLinear": 0.64,
            }
        )
        loaded = tk.loadData(ET.tostring(tree, encoding="unicode"))
    else:
        loaded = tk.loadFile(str(file))
    check(loaded and tk.getPageCount(), f"cannot engrave {file.name}")
    for j in range(1, tk.getPageCount() + 1):
        svg = direction_spacing(tk.renderToSVG(j))
        # Cairo does not load the web font embedded by Verovio. Use a real quarter glyph.
        svg = svg.replace(
            '<tspan font-family="Leipzig" font-size="720px">\ueca5</tspan>',
            '<tspan font-family="DejaVu Sans" font-size="485px">♩</tspan>',
        )
        if Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf").is_file():
            svg = svg.replace(
                'font-family="DejaVu Sans" font-size="485px">♩',
                'font-family="Arial Unicode MS" font-size="485px">♩',
            )
        # Cairo's toy text backend chooses the first family only.
        svg = re.sub(
            r'<tspan (font-size="[^"]+")>([^<>]*[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7ff][^<>]*)</tspan>',
            r'<tspan font-family="Noto Serif CJK JP" \1>\2</tspan>',
            svg,
        )
        if Path("/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc").is_file():
            svg = svg.replace('font-family="Noto Serif CJK JP"', 'font-family="Hiragino Sans"')
        yield svg.replace(
            'font-family="Times, serif"', 'font-family="DejaVu Serif, Noto Serif CJK JP, serif"'
        )


def pdf(s, keys, file, out, repeat=False):
    import cairosvg, pymupdf as fitz

    doc = fitz.open()
    title = (
        s.title if Path(file).stem == "ensemble" else s.title + " / " + s.labels.get(Path(file).stem, "")
    )
    # A repeat can also begin on a silent staff in the middle of a multi-page score.
    keep = bool(repeat and s.repeat_from > 1 and len(keys) > 1)
    for n, svg in enumerate(pages(file, keep_staves=keep), 1):
        page = doc.new_page(width=595.28, height=841.89)
        content = cairosvg.svg2pdf(bytestring=svg.encode())
        vec = fitz.open(stream=content, filetype="pdf")
        w, h = vec[0].rect.width, vec[0].rect.height
        dim = min(555 / w, 732 / h)
        x = (595.28 - w * dim) / 2
        page.show_pdf_page(fitz.Rect(x, 64, x + w * dim, 64 + h * dim), vec, 0)
        vec.close()
        fn = "japan" if not title.isascii() else "hebo"
        page.insert_text(
            (31, 40),
            title,
            fontsize=min(17, 435 / max(1, len(title) * (0.63 if fn == "hebo" else 1.02))),
            fontname=fn,
            color=(0.055, 0.137, 0.17),
        )
        page.insert_text(
            (484, 40),
            f"m.{s.repeat_from}   × {repeat_count(repeat)}" if repeat else "ONE PASS",
            fontsize=9,
            fontname="hebo",
            color=(0.045, 0.37, 0.37),
        )
        page.draw_line((31, 53), (564, 53), color=(0.1, 0.36, 0.35), width=0.65)
        page.insert_text(
            (31, 813),
            f"Q = {s.bars[1].bpm:g}    /    {s.n} bars",
            fontsize=8,
            fontname="helv",
            color=(0.22, 0.31, 0.35),
        )
        page.insert_text((538, 813), f"{n:02d}", fontsize=10, fontname="hebo")
    check(len(doc) > 0, "no PDF pages")
    doc.set_metadata({"title": title, "producer": "yt-dlp2score / Verovio"})
    doc.save(str(out), garbage=4, deflate=True)
    doc.close()


def scores(s, dest, repeat, pdf_enabled=True):
    dest.mkdir(parents=True, exist_ok=True)
    for name in s.labels:
        keys = s.members(name)
        path = dest / (name + ".musicxml")
        xml(s, keys, path, repeat)
        if pdf_enabled:
            pdf(s, keys, path, path.with_suffix(".pdf"), repeat)
