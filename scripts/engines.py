"""Rendering-side instrument adapters. Only score events, vetted bank entries and numeric controls."""

import ctypes as ct
from ctypes.util import find_library
import numpy as np
import soundfile as sf
from scipy import signal as ss
from functools import lru_cache
import hashlib, math, os
from pathlib import Path
from song import RATE, check, load, bounded, rows, replace, sha
from notation import XHEAD


def env(n, a=0.012, r=0.047):
    t = np.arange(n, dtype="f") / RATE
    smooth = lambda z: np.sin(np.minimum(z, 1.0) * (np.pi * 0.5)) ** 2
    return smooth(t / max(a, 0.0002)) * smooth(t[::-1] / max(r, 0.0002))


def peak(y, limit=1.0):
    return y * (limit / max(1.0e-7, float(np.abs(y).max())))


def samples(n, y):
    return np.pad(y[:n], (0, max(0, n - len(y))))


def control_map(s, k):
    location = s.root / "controls" / (k + ".csv")
    controls = {}
    if not location.exists():
        return {}
    for line in rows(location):
        name = line["id"]
        check(name in s.byid and s.byid[name].track == k, f"bad control ID {name}")
        r = s.byid[name]
        sec = bounded(
            line["offset_s"], 0, s.seconds(r.b) - s.seconds(r.a) + 0.00005, "control outside note"
        )
        cents = bounded(line["cents"], -300, 300, "pitch bend greater than 300 cents")
        gain = bounded(line["db"], -24, 12, "expression beyond control limits")
        points = controls.setdefault(name, [])
        check(not points or sec > points[-1][0], f"{name}: unsorted controls")
        points.append([sec, cents, gain])
    return {name: np.asarray(points).T for name, points in controls.items()}


class Bank:
    def __init__(self, folder=None):
        self.entries = {}
        self.spoken = {}
        self.credits = []
        self.used = {}
        self.files = {}
        self.choices = {}
        self.rounds = {}
        self.voices = {}
        if folder:
            self.base = Path(folder).expanduser().resolve()
            self.entries = load(self.file("bank.json"))

    def file(self, n):
        p = (self.base / n).resolve()
        check(
            p.is_relative_to(self.base)
            and p.exists()
            and "analysis" not in p.parts
            and not Path(n).is_absolute(),
            f"unapproved bank path {n}",
        )
        if p.is_file() and p not in self.files:
            self.files[p] = sha(p)
        return p

    def entry(self, t):
        ident = t["bank"]
        check(ident in self.entries, "bank entry missing: " + ident)
        v = self.entries[ident]
        check(
            v["type"] == t["kind"] and v.get("credit") and v.get("license"),
            "supply bank type, credit and license",
        )
        if ident not in self.used:
            self.used[ident] = v["type"]
            self.credits.append(v["credit"] + " / " + v["license"])
        return v

    def voice(self, t):
        obj = self.entry(t)
        if t["bank"] not in self.spoken:
            from chiaki import SingingVoice

            root = self.file(obj["file"])
            for name in SingingVoice.inputs:
                self.file(root.relative_to(self.base) / name)
            self.spoken[t["bank"]] = SingingVoice(root, threads=int(os.getenv("Y2S_THREADS", "2")))
            self.credits.append("Vocal: CHiAKi (DiffSinger)")
        return self.spoken[t["bank"]]

    @lru_cache(36)
    def source(self, file):
        p = self.file(file)
        check(
            p.suffix.lower() in (".flac", ".wav") and sf.info(p).duration <= 40,
            "expected a licensed one-shot, up to 40 s",
        )
        x, rate = sf.read(p, always_2d=True, dtype="float32")
        check(len(x) > 8 and np.isfinite(x).all(), "unusable instrument")
        return peak(x.mean(1)), rate

    @lru_cache(12)
    def filtered(self, file, cutoff):
        x, _ = self.source(file)
        if cutoff >= 1:
            return x
        # A symmetric lowpass avoids shifting the attack. Resample positions remain in source frames.
        taps = ss.firwin(129, max(0.002, 0.965 * cutoff), window=("kaiser", 9.0))
        return ss.oaconvolve(x, taps.astype("f"), mode="same")

    def choice(self, choices, r):
        if r.id not in self.choices:
            rank = lambda e: (e.get("art", "") != r.art, abs(int(e["midi"]) - r.midi))
            best = min(choices, key=rank)
            equivalents = [
                e for e in choices if all(e.get(a) == best.get(a) for a in ("midi", "art", "lo", "hi"))
            ]
            key = (r.track, tuple(e["file"] for e in equivalents))
            i = self.rounds.get(key, 0)
            self.rounds[key] = i + 1
            self.choices[r.id] = equivalents[i % len(equivalents)]
        return self.choices[r.id]

    def report(self, s):
        return {
            "files": [
                {"index": i, "type": p.suffix.lower(), "sha256": h}
                for i, (p, h) in enumerate(self.files.items())
            ],
            "models": self.used,
            "samples": {
                n: {
                    "key": int(e["midi"]),
                    "shift": s.byid[n].midi - int(e["midi"]),
                    "tune_cents": float(e.get("tune_cents", 0)),
                    "sha256": self.files[(self.base / e["file"]).resolve()],
                }
                for n, e in self.choices.items()
            },
        }


def curve(controls, note, t, i):
    if note.id in controls:
        c = controls[note.id]
        return np.interp(t, c[0], c[i])
    return 0.0


def sample(bank, track, r, t, ratio, kit):
    obj = bank.entry(track)
    choices = [
        i
        for i in obj["samples"]
        if (not kit or int(i["midi"]) == r.midi)
        and int(i.get("lo", 0)) <= r.vel <= int(i.get("hi", 127))
        and i.get("art", "") in ("", r.art)
    ]
    check(choices, f"no sample: {r.track} / {r.midi} / {r.vel}")
    entry = bank.choice(choices, r)
    x, sr = bank.source(entry["file"])
    # Interpolate at the instantaneous playback speed, including the optional pitch contour.
    step = 2 ** ((r.midi - int(entry["midi"]) + float(entry.get("tune_cents", 0)) * 0.01) / 12) * sr / RATE
    trim = int(entry.get("trim", 0))
    check(0 <= trim < len(x), "sample trim outside source")
    speeds = np.broadcast_to(ratio, (len(t),)) * step
    pos = np.cumsum(speeds) - speeds + trim
    x = bank.filtered(entry["file"], round(min(1.0, 1.0 / speeds.max()), 5))
    index = np.floor(pos).astype(np.int64)
    frac = pos - index

    def tap(shift):
        p = index + shift
        if "loop" in entry:
            p = np.where((p >= b) | ((pos >= b) & (p < a)), a + (p - a) % (b - a), p)
        return np.where((p >= 0) & (p < len(x)), x[p.clip(0, len(x) - 1)], 0.0)

    if "loop" in entry:
        a, b = map(int, entry["loop"])
        check(0 <= a < b <= len(x) and b - a > 32, "invalid loop in sample frames")
        # Bank loop endpoints should already match in level and phase.
    p, v, w, z = (tap(d) for d in (-1, 0, 1, 2))
    data = v + 0.5 * frac * (w - p + frac * (2 * p - 5 * v + 4 * w - z + frac * (3 * (v - w) + z - p)))
    return data * env(len(t), float(entry.get("attack", 0.002)), float(entry.get("release", 0.044)))


def instrument(track, r, t, ratio):
    freq = 440 * 2 ** ((r.midi - 69) / 12)
    phase = np.cumsum(np.broadcast_to(ratio, (len(t),))) * (2 * math.pi * freq / RATE)
    w = track.get("wave", "keys")
    if w == "keys":
        y = sum(
            np.sin(phase * i * math.sqrt(1 + 0.00021 * i * i))
            * np.exp(-t * (1 + 0.37 * i))
            * (0.62 ** (i - 1))
            for i in range(1, 9)
            if freq * i < 21000
        )
        y += 0.17 * np.sin(phase * 1.0013) * np.exp(-t * 1.25)
        return y * env(len(t), 0.003, 0.055)
    if w == "reed":
        ph = phase + 0.22 * np.sin(2 * np.pi * 5.3 * t) * np.minimum(t * 3, 1)
        y = np.sin(ph) + 0.29 * np.sin(3 * ph) + 0.09 * np.sin(5 * ph) + 0.16 * np.sin(2 * ph)
        return y * env(len(t), 0.033, 0.054)
    if w == "bass":
        y = 0.85 * np.sin(phase) + 0.27 * np.sin(phase * 2) + 0.17 * np.sin(3 * phase) * np.exp(-t * 6)
        return y * (0.52 + 0.48 * np.exp(-t * 4)) * env(len(t), 0.003, 0.035)
    if w == "bell":
        return sum(
            np.sin(phase * f) * k * np.exp(-t * d)
            for f, k, d in ((1, 1, 1.3), (2.01, 0.27, 3.7), (2.75, 0.25, 2), (5.03, 0.12, 5))
        ) * env(len(t), 0.002, 0.08)
    check(w in ("strings", "pad"), "unknown synth wave")
    saw = sum(
        (np.sin(i * phase * 0.998) + np.sin(i * phase * 1.002) + 0.85 * np.sin(i * phase)) / (i**1.12)
        for i in range(1, 12)
        if freq * i < 20000
    )
    return 0.42 * saw * env(len(t), 0.075 if w == "strings" else 0.18, 0.11)


def drum(r, t):
    rng = np.random.default_rng(int(hashlib.sha256(r.id.encode()).hexdigest()[:8], 16))
    z = rng.standard_normal(len(t))
    tone = lambda f, p, d: np.sin(2 * np.pi * (t * f + p * (1 - np.exp(-t * d)) / d))
    noise = lambda f: ss.sosfilt(ss.butter(3, f, "highpass", fs=RATE, output="sos"), z)
    k = r.midi
    if k in (35, 36):
        data = tone(48, 118, 32) * np.exp(-t * 11) + 0.29 * z * np.exp(-t * 180)
    elif k in (37, 38, 39, 40):
        data = 0.68 * tone(182, 124, 35) * np.exp(-t * 22) + 0.41 * noise(1200) * np.exp(-t * 14)
    elif k in XHEAD:
        d = 58 if k in (42, 44) else 10 if k == 46 else 4
        data = 0.21 * (noise(6300) + 0.25 * tone(7103, 9, 45)) * np.exp(-t * d)
    else:
        data = 0.74 * tone(84 * 2 ** ((k - 41) / 14.0), 65, 43) * np.exp(-t * 9) + 0.23 * z * np.exp(
            -t * 35
        )
    return data * env(len(t), 0.0007, 0.013)


def release_frames(s, k, r):
    if s.gated(k):
        return 0
    t = s.tracks[k]
    if "release_ms" in t:
        ms = float(t["release_ms"])
    elif r.art == "staccato":
        ms = 16
    elif s.kit(k):
        ms = 580 if r.midi in XHEAD and r.midi not in (42, 44) else 85
    else:
        ms = {"keys": 100, "bass": 55, "strings": 115, "pad": 210, "bell": 320}.get(t.get("wave"), 65)
    return round(ms * RATE / 1000)


def per_note(bank, s, k, track, notes, controls, out, offset):
    # A closed hat can choke an open one. Re-striking the same key damps its prior release.
    next_at, stop = {}, {}
    for r in reversed(notes):
        key = "hat" if s.kit(k) and r.midi in (42, 44, 46) else r.midi
        stop[r.id] = next_at.get(key, len(out))
        next_at[key] = offset + s.sample(r.a)
    for r in notes:
        a = offset + s.sample(r.a)
        b = offset + s.sample(r.hold)
        count = b - a
        if r.art == "staccato" and r.hold == r.b:
            count = max(1, round(count * 0.56))
        held = count
        count = min(count + release_frames(s, k, r), stop[r.id] - a, len(out) - a)
        t = np.arange(count, dtype=float) / RATE
        ratio = 2 ** (curve(controls, r, t, 1) / 1200.0)
        if track["kind"] == "drums":
            y = drum(r, t)
        elif track["kind"] == "sample":
            y = sample(bank, track, r, t, ratio, s.kit(k))
        else:
            y = instrument(track, r, t, ratio)
        if r.art == "roll" and track["kind"] == "drums":
            stride = max(1, round(60 * RATE / s.bars[r.bar].bpm / 8))
            y = sum(
                np.pad(drum(replace(r, id=r.id + "_" + str(i)), t[: count - i]), (i, 0))
                for i in range(0, min(count, held), stride)
            )
        if count > held:
            # Continue the oscillator / sample phase through note-off, then lose energy smoothly.
            y[held:] *= np.cos(np.linspace(0, np.pi / 2, count - held)) ** 2
        amp = (r.vel / 100.0) ** 1.28 * 10 ** (curve(controls, r, t, 2) / 20)
        out[a : a + count] += y * amp * 0.34


def sing(bank, s, k, track, notes, controls, out, offset):
    from chiaki import sing_phrase

    v = bank.voice(track)
    check(
        all(a.b <= b.a for a, b in zip(notes, notes[1:])),
        "place each singer on a separate monophonic track",
    )
    check(not s.pedals[k], "pedal not valid on a voice")
    lang = track["lang"]
    # Prefer natural breaths. Bound the inference window even on an uninterrupted phrase.
    groups = []
    for r in notes:
        if not groups or r.a != groups[-1][-1].b or s.seconds(r.b) - s.seconds(groups[-1][0].a) > 18:
            groups.append([])
        groups[-1].append(r)
    for group in groups:
        start = s.sample(group[0].a)
        n = s.sample(group[-1].b) - start
        phones = []
        times = []
        pitch = []
        levels = []
        for r in group:
            a = (s.sample(r.a) - start) / RATE
            b = (s.sample(r.b) - start) / RATE
            toks = [x.split(":") for x in r.phones.split()]
            weights = [
                bounded(q0[1] if len(q0) == 2 else 1, 0.001, 100, "invalid phoneme weight") for q0 in toks
            ]
            edges = np.r_[a, a + (b - a) * np.cumsum(weights) / sum(weights)]
            edges[-1] = b
            for (token, *_), on, off in zip(toks, edges, edges[1:]):
                check(
                    lang + "/" + token in v.words and lang + "/" + token in v.varwords,
                    f"{r.id}: unsupported phoneme {lang}/{token}",
                )
                check(off - on >= 0.012, f"{r.id}: provide at least 12 ms per phone")
                phones.append((float(on), float(off), token))
            u = np.unique(np.r_[np.arange(0, b - a, 0.01), max(0, b - a - 0.004)])
            times.extend(u + a)
            pitch.extend(r.midi + np.broadcast_to(curve(controls, r, u, 1), u.shape) / 100)
            levels.extend(
                (r.vel / 100) ** 1.1 * 10 ** (np.broadcast_to(curve(controls, r, u, 2), u.shape) / 20)
            )
        f0 = lambda t: np.interp(t, times, pitch)
        params = {
            key: float(track[key]) for key in ["sex", "force", "air", "rate", "depth"] if key in track
        }
        before = 0 if s.gated(k) else round(float(track.get("preutter_ms", 22)) * RATE / 1000)
        after = 0 if s.gated(k) else round(float(track.get("postutter_ms", 55)) * RATE / 1000)
        lo = max(0, offset + start - before)
        hi = min(len(out), offset + start + n + after)
        key = tuple(r.id for r in group)
        if key not in bank.voices:
            bank.voices[key] = sing_phrase(
                v,
                n / RATE,
                phones,
                f0,
                pre=before,
                post=after,
                shift=bounded(track.get("shift", 0), 0, 10, "invalid shift"),
                lang=lang,
                steps=int(bounded(track.get("steps", 20), 2, 100, "steps")),
                **params,
            )
        voice = bank.voices[key]
        check(np.max(abs(voice)) > 1e-6, f"silent voice at {group[0].id}")
        # Retain the dynamics of the model and the note plan. Do not normalize each syllable.
        skip = lo - (offset + start - before)
        mono = samples(hi - lo, voice[skip:]) * env(hi - lo, 0.004, 0.012)
        out[lo:hi] += mono * np.interp((np.arange(lo, hi) - offset - start) / RATE, times, levels)


def fluidsynth(bank, s, k, track, notes, out, offset):
    file = bank.file(bank.entry(track)["file"])
    check(file.suffix.lower() in (".sf2", ".sf3"), "expected a SoundFont")
    name = find_library("fluidsynth")
    check(name, "install libfluidsynth or select a different instrument")
    lib = ct.CDLL(name)
    P, I, S, V, F = ct.c_void_p, ct.c_int, ct.c_char_p, None, ct.c_double

    def fn(name, res, *args):
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
        return f

    settings = fn("new_fluid_settings", P)()
    synth = None
    try:
        fn("fluid_settings_setnum", I, P, S, F)(settings, b"synth.sample-rate", float(RATE))
        for key in ("synth.reverb.active", "synth.chorus.active"):
            fn("fluid_settings_setint", I, P, S, I)(settings, key.encode(), 0)
        synth = fn("new_fluid_synth", P, P)(settings)
        check(synth, "FluidSynth unavailable")
        sfid = fn("fluid_synth_sfload", I, P, S, I)(synth, os.fsencode(file), 0)
        check(sfid >= 0, "bad SoundFont")
        channel = 9 if s.kit(k) else 0
        check(
            fn("fluid_synth_program_select", I, P, I, I, I, I)(
                synth,
                channel,
                sfid,
                int(track.get("preset_bank", 128 if channel == 9 else 0)),
                int(track.get("program", 0)),
            )
            == 0,
            "unknown preset",
        )
        write = fn("fluid_synth_write_float", I, P, I, P, I, I, P, I, I)
        on = fn("fluid_synth_noteon", I, P, I, I, I)
        off = fn("fluid_synth_noteoff", I, P, I, I)
        silence = fn("fluid_synth_all_sounds_off", I, P, I)
        timeline = []
        for r in notes:
            a = offset + s.sample(r.a)
            b = offset + s.sample(r.hold)
            if r.art == "staccato" and r.hold == r.b:
                b = a + round((b - a) * 0.56)
            timeline.extend([(a, 1, r.midi, r.vel), (b, 0, r.midi, 0)])
        at = 0
        active = 0
        timeline.append((len(out), 2, 0, 0))
        for t, action, num, vel in sorted(timeline):
            if t > at:
                if active or not s.gated(k):
                    y = np.empty((t - at, 2), "f")
                    check(
                        write(synth, t - at, y.ctypes.data, 0, 2, y.ctypes.data, 1, 2) == 0,
                        "FluidSynth render error",
                    )
                    out[at:t] = y.mean(1)
                else:
                    silence(synth, channel)
                at = t
            if action == 2:
                break
            if action:
                check(on(synth, channel, num, vel) == 0, f"missing note {num}")
                active += 1
            else:
                off(synth, channel, num)
                active -= 1
    finally:
        if synth:
            fn("delete_fluid_synth", V, P)(synth)
        fn("delete_fluid_settings", V, P)(settings)


def play(s, k, bank, repeat=False):
    t = s.tracks[k]
    notes = [r for r in s.parts[k] if not repeat or r.bar >= s.repeat_from]
    offset = s.lead(False)
    n = offset + s.cycle() + s.tail_frames()
    out = np.zeros(n, "f")
    if not notes:
        return out
    c = control_map(s, k)
    if t["kind"] == "sf2":
        check(not c, "per-note curves require sample, synth or voice")
        fluidsynth(bank, s, k, t, notes, out, offset)
    elif t["kind"] == "chiaki":
        sing(bank, s, k, t, notes, c, out, offset)
    else:
        per_note(bank, s, k, t, notes, c, out, offset)
    check(np.isfinite(out).all(), f"nonfinite output {k}")
    if notes:
        check(np.max(np.abs(out)) > 1.0e-7, f"no sound on track {k}")
    return out
