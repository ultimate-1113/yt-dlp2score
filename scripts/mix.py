"""Master an ensemble and isolated channels at one gain. Clicks never enter the clean stems."""

import math
from song import RATE, check, Q, table, bounded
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


def fx(s, k, raw, spans):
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
        if np.max(room) > 0:
            z += room * reverb(y, time, rng) * 0.68
        if np.max(delay) > 0:
            z += delay * (echo(y, dt * (i + 1), 0.72) + echo(y, dt * (i + 3), 0.27))
        out[:, i] = z
    wet_taps(s, k, y, out)
    image = params("width", 1)
    if np.any(np.asarray(image) != 1):
        m = 0.5 * (out[:, 0] + out[:, 1])
        side = image * 0.5 * (out[:, 0] - out[:, 1])
        out[:, 0] = m + side
        out[:, 1] = m - side
    out *= np.asarray(gain).reshape((-1, 1))
    # A full rest is always digital zero, including the wet return.
    smooth_gate(out, spans)
    return out


def truepeak(x):
    value = 0.0
    for a in range(0, len(x), 2 * RATE):
        seg = x[max(0, a - 96) : a + 2 * RATE + 96]
        value = max(value, float(np.max(np.abs(ss.resample_poly(seg, 4, 1, axis=0)))))
    return value


def master(s, folder, bankdir=None):
    folder.mkdir(parents=True, exist_ok=True)
    bank = Bank(bankdir)
    if bankdir:
        check(not bank.base.is_relative_to(s.root / "analysis"), "use a distinct, vetted bank")
    mat = {}
    pks = {}
    masks = {}
    report = []
    for k in s.tracks:
        masks[k] = active(s, s.parts[k])
        mat[k] = fx(s, k, play(s, k, bank), masks[k])
        pks[k] = truepeak(mat[k])
        check(pks[k] > 1.0e-6 or not s.parts[k], f"silent {k}")
    mat["ensemble"] = np.sum(list(mat.values()), axis=0, dtype="d")
    masks["ensemble"] = active(s, s.notes)
    pks["ensemble"] = truepeak(mat["ensemble"])
    goal = bounded(s.cfg.get("target_peak_dbtp", -1.8), -24, -1, "target_peak_dbtp")
    check(pks["ensemble"] > 1.0e-6, "silent ensemble")
    trim = 10 ** (goal / 20) / max(pks.values())
    for k, x in mat.items():
        x *= trim
        sf.write(folder / (k + ".flac"), x, RATE, subtype="PCM_24")
        report.append(
            [
                k,
                len(x),
                round(db(pks[k] * trim), 3),
                round(db(np.sqrt(np.mean(x * x))), 3),
                len(masks[k]),
                sum(b - a for a, b in gaps(masks[k], len(x))),
            ]
        )
    table(
        folder.parent / "levels.csv",
        ["id", "frames", "peak_dbtp_4x", "rms_dbfs", "active_intervals", "rest_frames"],
        report,
    )
    # Do not copy input files, library paths or model weights into the release.
    (folder.parent / "credits.txt").write_text(
        "\n".join(dict.fromkeys([s.title, *s.cfg.get("credits", []), *bank.credits])) + "\n",
        encoding="utf-8",
    )
    return report


def sequences(s, laps, video=True):
    """(pass, bar, start, stop) at exact sample boundaries, incl. one lead and no duplicated pickup."""
    start = s.lead(video)
    if start:
        yield 0, 0, 0, start
    for j in range(laps):
        for i in range(1, s.n + 1):
            m = s.bars[i]
            yield j + 1, i, start + s.sample(m.a), start + s.sample(m.b)
        start += s.cycle()
    if s.tail_frames():
        yield laps, -1, start, start + s.tail_frames()


def ticks(s, k, laps):
    # Empty denotes the aggregate. Never put a click over a sounding note or pedal.
    musical = k != "ensemble"
    part = s.parts[k] if musical else s.notes
    for j, b, a, stop in sequences(s, laps):
        if b < 0 or (not musical and b > 0):
            continue
        step = s.bars[b].main if b else Q(1)
        bar = s.bars[b] if b else s.bars[1]
        off = bar.a if b else -s.count
        end = bar.b if b else Q(0)
        t = off
        while t + step <= end:
            if not any(e.a < t + step and e.hold > t for e in part):
                samp = a + s.sample(t) - s.sample(off)
                yield samp, t == off, min(s.sample(t + step) - s.sample(t), round(0.041 * RATE))
            t += step


def write_pass(s, base, k, path, laps, video, click=False):
    """Stream repeat bodies so even an extended duration doesn't allocate the entire song."""
    lead = s.lead(False)
    target = s.lead(video)
    x, rate = sf.read(base / (k + ".flac"), always_2d=True, dtype="float32")
    check(rate == RATE and len(x) == lead + s.cycle() + s.tail_frames(), "bad master duration")
    check(not click or video, "clicks require practice time")
    schedule = list(ticks(s, k, laps)) if click else []

    def chunk(out, data, at):
        y = data.copy()
        for onset, strong, duration in schedule:
            i = onset - at
            if 0 <= i < len(y):
                n = min(duration, len(y) - i)
                t = np.arange(n) / RATE
                sound = (
                    np.sin(2 * np.pi * (1540 if strong else 1080) * t)
                    * np.exp(-85 * t)
                    * 0.21
                    * env(n, 0.0006, 0.005)
                ).astype("f")
                check(np.max(abs(y[i : i + n])) < 2.0e-6, "click would overlap music")
                y[i : i + n] += sound[:, None]
        out.write(y)

    with sf.SoundFile(path, "w", samplerate=RATE, channels=2, subtype="PCM_24") as out:
        if target:
            chunk(out, np.pad(x[:lead], ((target - lead, 0), (0, 0))), 0)
        for j in range(laps):
            chunk(out, x[lead : lead + s.cycle()], target + j * s.cycle())
        if s.tail_frames():
            out.write(x[lead + s.cycle() :])
    return schedule
