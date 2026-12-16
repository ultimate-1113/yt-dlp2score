"""Master an ensemble and isolated channels at one gain. Clicks never enter the clean stems."""

import math, tempfile
from pathlib import Path
from song import RATE, check, Q, table, bounded, save
from engines import Bank, play, env
import numpy as np
from scipy import signal as ss
import soundfile as sf


def db(x):
    return float(20 * np.log10(max(1e-8, float(x))))


def active(s, events):
    p = s.lead(False)
    spans = []
    for e in events:
        a, b = p + s.sample(e.a), p + s.sample(e.hold)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return spans


def gaps(spans, n):
    last = 0
    for a, b in spans:
        if a > last:
            yield last, a
        last = b
    if n > last:
        yield last, n


def echo(y, delay, gain):
    z = np.zeros_like(y)
    if delay < len(y):
        z[delay:] += gain * y[:-delay]
    return z


def smooth_gate(y, spans):
    for a, b in gaps(spans, len(y)):
        y[a:b] = 0.0
    for a, b in spans:
        fade = min(192, (b - a) // 2)
        if fade > 0:
            w = (np.sin(np.linspace(0, np.pi / 2.0, fade)) ** 2)[:, None]
            y[a : a + fade] *= w
            y[b - fade : b] *= w[::-1]


def reverb(y, sec, rng):
    t = np.arange(round(RATE * sec)) / RATE
    ir = rng.normal(size=len(t)) * np.exp(-6.91 * t / sec)
    ir[: round(0.024 * RATE)] = 0
    ir = ss.sosfilt(ss.butter(2, [180, 6700], fs=RATE, btype="band", output="sos"), ir)
    ir /= max(0.00001, np.linalg.norm(ir))
    return ss.oaconvolve(y, ir.astype("f"), mode="full")[: len(y)]


def lowpass(data, points):
    if not isinstance(points, np.ndarray):
        if points >= 21000:
            return data
        return ss.sosfilt(ss.butter(2, points, fs=RATE, output="sos"), data).astype("f")
    # Parallel fixed filters interpolate in log frequency without resetting states.
    h = np.log2(points.clip(80, 22000))
    if np.ptp(h) < 0.01:
        return lowpass(data, float(points[0]))
    z = np.zeros_like(data)
    for k in range(int(np.floor(h.min() * 2)), int(np.ceil(h.max() * 2)) + 1):
        weight = np.maximum(0.0, 1.0 - abs(2 * h - k))
        if weight.max() > 0:
            z += weight * lowpass(data, min(22000, 2 ** (0.5 * k)))
    return z


def wet_taps(s, k, raw, waves):
    """Filtered score-only delay taps. Optional active window is measured at the receiving end."""
    for tap in s.tracks[k].get("echo_taps", []):
        dt = bounded(tap["seconds"], 0.01, 5, "tap length")
        gain = 10 ** (bounded(tap["db"], -80, 0, "tap gain") / 20)
        pan = bounded(tap["pan"], -1, 1, "tap pan")
        low = bounded(tap.get("low", 160), 20, 9000, "echo high pass")
        high = bounded(tap.get("high", 6200), low + 10, 20500, "echo low pass")
        onset = s.lead(False) + s.sample(s.place(*tap["from"])) if "from" in tap else 0
        stop = s.lead(False) + s.sample(s.place(*tap["to"])) if "to" in tap else len(raw)
        check(onset < stop, "tap endpoints crossed")
        # "from" and "to" bound the return. A previous note can reach the window
        # after the chosen delay, even if it started before the return was opened.
        delay_frames = round(dt * RATE)
        if stop <= delay_frames:
            continue
        start = onset - delay_frames
        lookback = max(0, start - RATE // 2)
        source = raw[lookback : stop - delay_frames]
        band = ss.sosfilt(ss.butter(2, [low, high], btype="band", fs=RATE, output="sos"), source)
        part = np.zeros(stop - onset)
        part[max(0, -start) :] = band[max(0, start) - lookback :]
        part *= gain * env(len(part), 0.006, 0.03)
        a = (pan + 1) * math.pi / 4
        waves[onset:stop, 0] += part * math.cos(a)
        waves[onset:stop, 1] += part * math.sin(a)


def fx(s, k, raw, spans, panels=None):
    t = s.tracks[k]
    n = len(raw)

    def params(key, default):
        p = s.auto.get((k, key))
        if p is None:
            return float(t.get(key, default))
        a, v = zip(*p)
        return np.interp((np.arange(n) - s.lead(False)) / RATE, a, v).astype("f")

    drive = params("drive", 0)
    y = raw
    if np.max(drive) > 0:
        w = 10 ** (drive / 20)
        mix = np.minimum(1.0, drive / 4)
        y = raw * (1 - mix) + mix * np.tanh(w * raw) / np.maximum(w**0.5, 0.1)
    y = lowpass(y, params("lpf", 22000))
    depth = params("depth_db", 0)
    if np.max(depth) > 0:
        check(("pulse_hz" in t) != ("pulse_q" in t), "choose pulse_hz or pulse_q")
        phase = float(t.get("phase", 0))
        time_axis = (np.arange(n) - s.lead(False)) / RATE
        if "pulse_q" in t:
            vals = [s.bars[j] for j in s.order]
            stamps = [m.sec for m in vals] + [s.duration]
            quarters = [float(m.a) for m in vals] + [float(s.end)]
            cycles = np.interp(time_axis, stamps, quarters) / bounded(t["pulse_q"], 0.05, 16, "pulse_q")
        else:
            cycles = time_axis * bounded(t["pulse_hz"], 0.03, 22, "pulse_hz")
        y = y * 10 ** (-depth * (1 + np.cos(2 * np.pi * (cycles + phase))) / 40)

    gain = 10 ** (params("db", -6) / 20)
    pan = (params("pan", 0) + 1) * np.pi / 4
    room = params("room", 0.09)
    delay = params("delay", 0)
    time = bounded(t.get("rt60", 1.3), 0.12, 8, "invalid rt60")
    dt = round(RATE * bounded(t.get("delay_s", 0.252), 0.02, 3, "invalid delay"))
    rng = np.random.default_rng(917)
    out = np.empty((n, 2), "f")
    if panels is not None:
        panels["dry"] = np.column_stack((raw * np.cos(pan), raw * np.sin(pan))).astype("f")
        panels["direct"] = np.empty_like(out)
    delay_mix = params("comb_mix", 0)
    moving = np.max(delay_mix) > 0
    if moving:
        center = params("comb_ms", 4)
        speed = bounded(t.get("comb_hz", 0.0), 0, 8, "modulation speed")
        depth = bounded(t.get("comb_depth_ms", 0.0), 0, 12, "modulation width")
        indices = np.arange(n)

    for i, v in enumerate((np.cos(pan), np.sin(pan))):
        z = y * v
        if moving:
            # Fractional delays can follow a measured sweep and a slower oscillator simultaneously.
            lag = center + depth * np.sin(2 * np.pi * (indices / RATE * speed + i * 0.24))
            shifted = np.interp(indices - np.maximum(0.2, lag) * RATE / 1000.0, indices, y, left=0, right=0)
            z += delay_mix * shifted * 0.7071
        if panels is not None:
            panels["direct"][:, i] = z
        if np.max(room) > 0:
            z += room * reverb(y, time, rng) * 0.68
        if np.max(delay) > 0:
            z += delay * (echo(y, dt * (i + 1), 0.72) + echo(y, dt * (i + 3), 0.27))
        out[:, i] = z
    wet_taps(s, k, y, out)
    image = params("width", 1)
    for buf in [out, *(panels or {}).values()]:
        if np.any(np.asarray(image) != 1) and (panels is None or buf is not panels["dry"]):
            m = 0.5 * (buf[:, 0] + buf[:, 1])
            side = image * 0.5 * (buf[:, 0] - buf[:, 1])
            buf[:, 0], buf[:, 1] = m + side, m - side
        buf *= np.asarray(gain).reshape((-1, 1))
        if s.gated(k):
            smooth_gate(buf, spans)
        elif not spans:
            buf[:] = 0
        else:
            # FFT convolution can leak numerical dust before the first source sample.
            pre = round(float(t.get("preutter_ms", 22)) * RATE / 1000) if t["kind"] == "chiaki" else 0
            buf[: max(0, spans[0][0] - pre)] = 0
            fade = min(len(buf), round(0.035 * RATE), max(96, s.tail_frames() // 2))
            buf[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade))[:, None] ** 2
            buf[-1] = 0
    if panels is not None:
        panels["return"] = out - panels["direct"]
    return out


def truepeak(x):
    value = 0.0
    for a in range(0, len(x), 2 * RATE):
        seg = x[max(0, a - 96) : a + 2 * RATE + 96]
        value = max(value, float(np.max(np.abs(ss.resample_poly(seg, 4, 1, axis=0)))))
    return value


PCM = 1 << 23


def read_pcm(path):
    x, rate = sf.read(path, always_2d=True, dtype="int32")
    check(rate == RATE and x.shape[1] == 2 and sf.info(path).subtype == "PCM_24", "expected stereo PCM24")
    return x >> 8


def pcm_block(x):
    check(x.min(initial=0) >= -PCM and x.max(initial=0) < PCM, "24-bit mix overflow")
    return x.astype("int32") << 8


def chain(s, first, loop, laps, video=False):
    """Overlap-add post-effect tails. A return never replays the introduction's ringing notes."""
    lead, end = s.lead(False), len(first) - s.tail_frames()
    period = s.period()
    check(end == lead + s.cycle() and len(loop) == period + s.tail_frames(), "bad loop material")
    pad = s.lead(video) - lead
    if pad:
        yield np.zeros((pad, 2), first.dtype)
    yield first[:end]
    trail = first[end:]
    for _ in range(1, laps):
        body = loop.copy()
        body[: len(trail)] += trail
        yield body[:period]
        trail = body[period:]
    if len(trail):
        yield trail


def worst_peak(s, first, loop):
    # After this many periods even the longest tail has settled to an identical overlap.
    n = 2 + math.ceil(s.tail_frames() / s.period())
    p = max(truepeak(first), truepeak(loop))
    prior = None
    for piece in chain(s, first, loop, n):
        if prior is not None:
            p = max(p, truepeak(np.concatenate((prior, piece[: s.tail_frames() + 128]))))
        prior = piece[-128:]
    return p


def master(s, folder, bankdir=None, diagnostics=False):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "loop").mkdir(exist_ok=True)
    bank = Bank(bankdir)
    if bankdir:
        check(not bank.base.is_relative_to(s.root / "analysis"), "use a distinct, vetted bank")
    cut = s.lead(False) + s.sample(s.return_q)
    size = s.lead(False) + s.body_frames(1) + s.tail_frames()
    mixes = [np.zeros((n, 2), "d") for n in (size, size - cut)]
    pks, report = {}, []
    # Keep RAM bounded by the length of a pass, independent of the number of staves.
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".layers-") as tmp:
        tmp = Path(tmp)
        for k, track in s.tracks.items():
            spans = active(s, s.parts[k])
            panels = {} if diagnostics else None
            first = fx(s, k, play(s, k, bank), spans, panels)
            if panels is not None:
                for name, buf in panels.items():
                    np.save(tmp / f"{k}.{name}", buf)
                del panels, buf
            if any(e.bar < s.repeat_from for e in s.parts[k]):
                notes = [e for e in s.parts[k] if e.bar >= s.repeat_from]
                loop = fx(s, k, play(s, k, bank, True), active(s, notes))[cut:].copy()
            else:
                loop = first[cut:].copy()
            bank.voices.clear()
            for idx, buf in enumerate((first, loop)):
                mixes[idx] += buf
                np.save(tmp / f"{k}.{idx}", buf)
            pks[k] = worst_peak(s, first, loop)
            check(np.isfinite(pks[k]) and (pks[k] > 1.0e-6 or not s.parts[k]), f"silent or invalid {k}")
            del first, loop, buf
        for k, names in s.groups.items():
            group = [np.zeros(x.shape, "d") for x in mixes]
            for name in names:
                for idx in range(2):
                    group[idx] += np.load(tmp / f"{name}.{idx}.npy", mmap_mode="r")
            pks[k] = worst_peak(s, *group)
            del group
        pks["ensemble"] = worst_peak(s, *mixes)
        check(pks["ensemble"] > 1.0e-6, "silent ensemble")
        goal = bounded(s.cfg.get("target_peak_dbtp", -1.8), -24, -1, "target_peak_dbtp")
        # A single scalar for every track and pass. Never distribute an instantaneous bus gain.
        trim = 10 ** (goal / 20) / max(pks.values())
        sums = [np.zeros(x.shape, "int64") for x in mixes]
        del mixes
        for k in [*s.tracks, *s.groups, "ensemble"]:
            for idx, dest in enumerate((folder, folder / "loop")):
                if k == "ensemble":
                    q = sums[idx]
                elif k in s.groups:
                    q = np.zeros(sums[idx].shape, "int64")
                    for member in s.members(k):
                        q += read_pcm(dest / (member + ".flac"))
                else:
                    signal = np.load(tmp / f"{k}.{idx}.npy", mmap_mode="r")
                    q = np.rint(signal.astype("d") * (trim * PCM)).astype("int32")
                    sums[idx] += q
                sf.write(dest / (k + ".flac"), pcm_block(q), RATE, subtype="PCM_24")
                if idx == 0:
                    rms = np.sqrt(np.mean(np.square(q.astype("d")))) / PCM
                    first_peak = truepeak(q.astype("d")) / PCM
            runs = active(s, s.events(k))
            report.append(
                [
                    k,
                    size,
                    round(db(pks[k] * trim), 3),
                    round(db(rms), 3),
                    len(runs),
                    sum(b - a for a, b in gaps(runs, size)),
                    trim,
                    round(db(first_peak), 3),
                ]
            )
            if diagnostics and k in s.tracks:
                # Floating-point intermediates handle cancellations without another normalisation.
                for name in ("dry", "direct", "return"):
                    dest = folder.parent / "diagnostics" / name
                    dest.mkdir(parents=True, exist_ok=True)
                    sf.write(
                        dest / (k + ".wav"), np.load(tmp / f"{k}.{name}.npy") * trim, RATE, subtype="FLOAT"
                    )
    table(
        folder.parent / "levels.csv",
        [
            "id",
            "frames",
            "peak_dbtp_4x",
            "rms_dbfs",
            "active_intervals",
            "rest_frames",
            "fixed_gain",
            "first_peak_dbtp_4x",
        ],
        report,
    )
    save(folder.parent / "sources.json", bank.report(s))
    (folder.parent / "credits.txt").write_text(
        "\n".join(dict.fromkeys([s.title, *s.cfg.get("credits", []), *bank.credits])) + "\n",
        encoding="utf-8",
    )
    return report


def sequences(s, laps, video=True):
    """Absolute frame positions including one count-in, a possible intro, and one terminal tail."""
    start = s.lead(video)
    if start:
        yield 0, 0, 0, start
    for lap in range(1, laps + 1):
        offset = start + (lap - 1) * s.period()
        for i in s.lap_bars(lap):
            m = s.bars[i]
            yield lap, i, offset + s.sample(m.a), offset + s.sample(m.b)
    if s.tail_frames():
        end = start + s.body_frames(laps)
        yield laps, -1, end, end + s.tail_frames()


def ticks(s, k, laps):
    # Clicks belong only to full beats with no attack, sustained note, pedal or vocal pickup.
    musical = k != "ensemble"
    part = s.events(k)
    by_lap = {}
    for lap, b, a, stop in sequences(s, laps):
        if b < 0 or (not musical and b > 0):
            continue
        key = (lap > 1, b)
        if key not in by_lap:
            step = s.bars[b].main if b else Q(1)
            off = s.bars[b].a if b else -s.count
            end = s.bars[b].b if b else Q(0)
            starts = []
            t = off
            while t + step <= end:
                left, right = s.sample(t), s.sample(t + step)
                if not any(
                    (lap <= 1 or e.bar >= s.repeat_from) and e.a < t + step and e.hold > t for e in part
                ):
                    length = min(right - left, round(0.041 * RATE))
                    # Keep pre-utterances intelligible. Returns can coexist with a click.
                    if not any(
                        (lap <= 1 or e.bar >= s.repeat_from)
                        and s.tracks[e.track]["kind"] == "chiaki"
                        and s.sample(e.a)
                        - round(float(s.tracks[e.track].get("preutter_ms", 22)) * RATE / 1000)
                        < left + length
                        and s.sample(e.b)
                        + round(float(s.tracks[e.track].get("postutter_ms", 55)) * RATE / 1000)
                        > left
                        for e in part
                    ):
                        starts.append((left - s.sample(off), t == off, length))
                t += step
            by_lap[key] = starts
        for when, strong, length in by_lap[key]:
            yield a + when, strong, length


def click_wave(strong, n):
    t = np.arange(n) / RATE
    sound = (
        np.sin(2 * np.pi * (1540 if strong else 1080) * t) * np.exp(-85 * t) * 0.10 * env(n, 0.0006, 0.005)
    )
    return np.rint(sound * PCM).astype("int32")[:, None]


def click_chunks(chunks, schedule):
    it = iter(schedule)
    mark = next(it, None)
    start = 0
    for buf in chunks:
        end = start + len(buf)
        if mark is not None and mark[0] < end:
            buf = buf.copy()
        while mark and mark[0] < end:
            a, strong, n = mark
            lo, hi = max(a, start), min(a + n, end)
            buf[lo - start : hi - start] += click_wave(strong, n)[lo - a : hi - a]
            if hi < a + n:
                break
            mark = next(it, None)
        yield buf
        start = end
    check(mark is None, "click outside audio")


def write_pass(s, base, k, path, laps, video, click=False):
    check(not click or video, "clicks require practice time")
    schedule = list(ticks(s, k, laps)) if click else []
    first = read_pcm(base / (k + ".flac"))
    loop = read_pcm(base / "loop" / (k + ".flac"))
    with sf.SoundFile(path, "w", samplerate=RATE, channels=2, subtype="PCM_24") as out:
        for block in click_chunks(chain(s, first, loop, laps, video), schedule):
            out.write(pcm_block(block))
    return schedule
