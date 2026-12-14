"""Read-only reference path. Analysis exports numbers, never samples, to the performance project."""

import math, subprocess, tempfile
from pathlib import Path
from fractions import Fraction as Q
from urllib.parse import urlparse
import soundfile as sf
import numpy as np
from scipy import fft, signal as ss, ndimage
from song import Song, sha, check, save, table, FIELDS

SR = 24000


def ingest(root, src):
    a = Path(root).resolve() / "analysis"
    dest = a / "reference.flac"
    check(not dest.exists(), "reference already exists, choose a new project or archive analysis/ first")
    a.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a) as td:
        if urlparse(src).scheme.lower() in ("https", "http"):
            url = urlparse(src)
            check(url.hostname and not url.username and not url.password, "use an ordinary media URL")
            # Ignore global/user configs, external postprocessors and playlists.
            args = [
                "yt-dlp",
                "--ignore-config",
                "--no-playlist",
                "--no-progress",
                "-f",
                "bestaudio/best",
                "--print",
                "after_move:filepath",
                "-o",
                str(Path(td) / "input.%(ext)s"),
                "--",
                src,
            ]
            file = Path(subprocess.check_output(args, text=True).strip().splitlines()[-1])
            check(file.resolve().parent == Path(td), "unexpected download path")
            origin = "web"
        else:
            file = Path(src).expanduser().resolve()
            check(file.is_file(), f"file missing: {file.name}")
            origin = "attachment"
        tmp = Path(td) / "ref.flac"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(file),
                "-map",
                "0:a:0",
                "-vn",
                "-map_metadata",
                "-1",
                "-ar",
                str(SR),
                "-ac",
                "2",
                "-c:a",
                "flac",
                "-sample_fmt",
                "s16",
                str(tmp),
            ],
            check=True,
        )
        info = sf.info(tmp)
        check(info.frames >= SR / 2, "insufficient audio")
        result = {
            "origin": origin,
            "input_sha256": sha(file),
            "analysis_sha256": sha(tmp),
            "seconds": info.frames / SR,
            "hz": SR,
        }
        tmp.replace(dest)
        save(a / "origin.json", result)
    return result


def excerpt(root, start=0.0, duration=None, stem="reference", mono=True):
    check("/" not in stem and "\\" not in stem and stem not in (".", ".."), "invalid analysis stem")
    file = Path(root) / "analysis" / (stem + ".flac")
    with sf.SoundFile(file) as h:
        check(h.samplerate == SR, "analysis stems must start at source time zero and use 24000 Hz")
        beg = round(start * SR)
        n = h.frames - beg if duration is None else round(duration * SR)
        check(
            0 < n and beg + n <= h.frames + 2 and beg < h.frames and max(0, beg) < beg + n,
            "reference interval falls outside file",
        )
        h.seek(max(beg, 0))
        y = h.read(n + min(0, beg), dtype="float32", always_2d=True)
        if beg < 0:
            y = np.pad(y, ((-beg, 0), (0, 0)))
        y = y[:n]
        if len(y) < n:
            y = np.pad(y, ((0, n - len(y)), (0, 0)))
    return y.mean(axis=1) if mono else y


def onset(x):
    hop = 240
    win = 960
    z = np.pad(x, (win // 2, win // 2))
    frames = np.lib.stride_tricks.sliding_window_view(z, win)[::hop]
    vals = []
    last = None
    for i in range(0, len(frames), 768):
        m = np.log1p(np.abs(fft.rfft(frames[i : i + 768] * np.hanning(win).astype("f"), axis=1)) * 4)
        prev = m[:1] if last is None else last
        vals.extend(np.maximum(0, np.diff(m, axis=0, prepend=prev)).mean(1))
        last = m[-1:]
    return np.asarray(vals)


def autocorr(d):
    a = d - np.mean(d)
    c = ss.correlate(a, a, mode="full", method="fft")[len(a) - 1 :]
    power = np.r_[0.0, np.cumsum(a.astype("d") ** 2)]
    return c / np.maximum(np.sqrt(np.maximum(0, power[:0:-1] * (power[-1] - power[:-1]))), 1.0e-10)


def survey(root, hint=None, limit=720):
    y = excerpt(root, duration=min(limit, sf.info(Path(root) / "analysis/reference.flac").duration))
    f = onset(y)
    check(f.max() > 1.0e-6, "no attacks detected")
    c = autocorr(f)
    beats = ss.find_peaks(c[: min(len(c), 174)], distance=3)[0]
    # Fit sub-frame lag across several pulses. A single maximum can favor half tempo.
    tempi = []
    multiples = np.array([1, 2, 3, 4, 6, 8], float)
    weights = np.array([4, 2.5, 1, 2, 1, 1], float)
    for j in beats:
        if j < 25 or j > 150:
            continue
        candidate = j + np.arange(-12, 13) / 12
        pulse = candidate[:, None] * multiples
        scores = np.interp(pulse, np.arange(len(c)), c, left=0, right=0) @ weights / weights.sum()
        at = float(candidate[np.argmax(scores)])
        tempi.append({"bpm": round(6000 / at, 3), "weight": round(float(scores.max()), 5)})
    tempi = sorted(tempi, key=lambda item: -item["weight"])[:7]
    candidates = ss.find_peaks(c, distance=45)[0]
    tol = 2 if hint is None else float(hint) * 0.18
    candidates = [
        k
        for k in candidates
        if (k > 300 or hint) and k < len(f) * 0.82 and (not hint or abs(k * 0.01 - float(hint)) < tol)
    ]
    candidates = sorted(candidates, key=lambda j: -c[j])[:12]
    if hint and 0 < float(hint) < len(y) / SR - 0.5:
        candidates.append(round(hint * 100))
    down = ss.resample_poly(y, 1, 6)
    loops = []
    for j in candidates:
        rate = SR // 6
        lag = round(j * 0.01 * rate)
        tol = min(round(rate * 0.14), lag // 5)
        avail = len(down) - lag - tol
        if avail < rate // 2:
            continue
        length = min(rate * 6, max(rate // 3, avail // 3))
        offsets = []
        for frac in [0.05, 0.43, 0.91]:
            s = int((avail - length) * frac)
            a = down[s : s + length]
            b = down[s + lag - tol : s + lag + tol + length]
            cor = ss.correlate(b, a, "valid", method="fft")
            power = np.r_[0.0, np.cumsum(b.astype(float) ** 2)]
            cor = cor / np.maximum(
                np.sqrt(np.maximum(0, power[length:] - power[:-length])) * np.linalg.norm(a), 1.0e-8
            )
            ix = int(cor.argmax())
            offsets.append((lag - tol + ix, float(cor[ix])))
        l = int(np.median([i[0] for i in offsets]))
        if any(abs(x["seconds"] - l / rate) < 0.01 for x in loops):
            continue
        reliable = [co if abs(ll - l) <= 3 else 0 for ll, co in offsets]
        loops.append(
            dict(
                seconds=l / rate,
                consensus=round(float(np.median(reliable)), 5),
                anchor_seconds=[round(i / rate, 5) for i, v in offsets],
                correlation=[round(v, 4) for i, v in offsets],
            )
        )
    by = sorted(loops, key=lambda x: -x["consensus"])
    # Prefer the shortest period close to the best match, flag all multiples.
    if by and by[0]["consensus"] > 0.5:
        best = min(
            (x for x in by if x["consensus"] > by[0]["consensus"] - 0.04), key=lambda z: z["seconds"]
        )
    else:
        best = None
    ans = {
        "seconds_scanned": len(y) / SR,
        "bpm_hypotheses": tempi,
        "period_candidate": best,
        "periods": by,
        "review": "Inspect multiple anchors and a final cadence. Resolve tempo multiples and bar grouping by ear.",
    }
    save(Path(root) / "analysis/survey.json", ans)
    return ans


def attack_indices(x):
    f = onset(x)
    ctr = ndimage.median_filter(f, size=21)
    ratio = (f - ctr) / max(float(np.quantile(f, 0.97)), 1.0e-7)
    return [
        (i * 0.01, float(ratio[i]))
        for i in ss.find_peaks(ratio, height=0.14, distance=5, prominence=0.1)[0]
    ]


def meters(x):
    if not len(x):
        return [-120.0] * 5
    a = x.mean(1)
    # Two-stage K weighting at this sample rate computed from the ITU parameters.
    K = math.tan(math.pi * 1681.974450955533 / SR)
    V = 10 ** (3.99984385397 / 20)
    B = V**0.499666774155
    r = K / 0.7071752369554196
    d = 1 + r + K * K
    b = [(V + B * r + K * K) / d, 2 * (K * K - V) / d, (V - B * r + K * K) / d]
    p = [1, 2 * (K * K - 1) / d, (1 - r + K * K) / d]
    k = math.tan(math.pi * 38.13547087602444 / SR)
    r = k / 0.5003270373238773
    d = 1 + r + k * k
    w = ss.lfilter(
        [1, -2, 1], [1, 2 * (k * k - 1) / d, (1 - r + k * k) / d], ss.lfilter(b, p, x, axis=0), axis=0
    )
    db = lambda v: 10 * math.log10(max(1.0e-12, float(v)))

    def band(l, h):
        return db(np.mean(ss.sosfilt(ss.butter(3, [l, h], btype="bandpass", fs=SR, output="sos"), a) ** 2))

    return [
        db(np.mean((w**2).sum(1))) - 0.691,
        band(30, 180),
        band(300, 2800),
        band(5500, 9000),
        db(np.mean(((x[:, 0] - x[:, -1]) * 0.5) ** 2)) - db(np.mean(a**2)),
    ]


def rough_tones(y, lo=30, hi=95):
    if len(y) < 80:
        return []
    block = y[: min(SR, len(y))]
    n = fft.next_fast_len(max(16384, len(block)))
    spec = np.abs(fft.rfft(np.hanning(len(block)) * block, n))
    peaks = ss.find_peaks(spec, distance=max(1, round(n * 7 / SR)))[0]
    pitches = []
    for i in sorted(peaks, key=lambda j: -spec[j])[:35]:
        if spec[i] < spec.max() * 0.075 or spec[i] < 0.002:
            break
        v = round(69 + 12 * np.log2(i * SR / (n * 440)))
        if lo <= v <= hi and v not in pitches:
            pitches.append(int(v))
        if len(pitches) >= 6:
            break
    return pitches


def inspect(root, mix=None):
    s = Song(root, notes=(Path(root) / "notes.csv").is_file())
    results = []
    details = []
    wave = None
    if mix:
        from scipy.signal import resample_poly

        wave, rate = sf.read(mix, dtype="float32", always_2d=True)
        check(
            rate == 48000 and len(wave) >= s.lead(False) + s.cycle(),
            "use the clean, sample-accurate ensemble FLAC",
        )
        wave = resample_poly(wave[s.lead(False) : s.lead(False) + s.cycle()], 1, 2)
    for j in range(1, s.n + 1):
        m = s.bars[j]
        start = m.sec
        duration = s.seconds(m.b) - start
        z = excerpt(root, s.ref0 + start, duration, mono=False)
        x = z.mean(1)
        atks = attack_indices(x)
        ev = [r for r in s.notes if r.bar == j]
        new = []
        for dt, p in atks:
            if dt >= duration:
                continue
            near = min([abs(s.seconds(e.a) - start - dt) for e in ev] + [duration - dt])
            pos = dt * m.bpm / 60
            # Compare the triplet and binary grid at the same time resolution.
            qt = round(pos * 6) / 6
            qd = round(pos * 4) / 4
            trip = abs(qt - pos) + 0.025 < abs(qd - pos)
            if near > 0.062:
                new.append(str(round(pos, 3)))
            startframe = max(0, round((dt - 0.012) * SR))
            notes = rough_tones(x[startframe : startframe + int(0.14 * SR)])
            details.append(
                [
                    j,
                    round(start + s.ref0 + dt, 4),
                    round(pos, 4),
                    round(p, 3),
                    str(Q(round(pos * 12), 12)),
                    int(trip),
                    round(near * 1000),
                    ",".join(map(str, notes)),
                ]
            )
        src = meters(z)
        delta = []
        mae = ""
        if wave is not None:
            demo = wave[round(start * SR) : round((start + duration) * SR)]
            delta = np.asarray(meters(demo)) - src

            def dbs(a):
                return np.array(
                    [
                        10 * math.log10(1.0e-9 + np.mean(w * w))
                        for w in np.array_split(a, max(1, round(float(m.length) * 4)))
                    ]
                )

            mae = round(float(np.mean(abs(dbs(z) - dbs(demo)))), 2)
        results.append(
            [
                j,
                m.meter,
                m.bpm,
                round(start + s.ref0, 5),
                round(start + s.lead(False) / 48000, 5),
                round(start + s.lead(True) / 48000, 5),
                len(ev),
                len(atks),
                " ".join(new),
                *[sum(r.track == k for r in ev) for k in s.tracks],
                *[round(e, 2) for e in src],
                *[round(e, 2) for e in delta],
                mae,
            ]
        )
    bands = ["K_dB", "bass_dB", "mid_dB", "high_dB", "side_mid_dB"]
    table(
        s.root / "analysis/bar-review.csv",
        [
            "bar",
            "meter",
            "bpm",
            "reference_s",
            "clean_s",
            "video_s",
            "events",
            "attacks",
            "check_at_q",
            *s.tracks,
            *bands,
            *(["delta_" + k for k in bands] if mix else []),
            "16th_MAE_dB",
        ],
        results,
    )
    table(
        s.root / "analysis/attacks.csv",
        [
            "bar",
            "source_s",
            "at_q",
            "strength",
            "nearest_grid",
            "possible_triplet",
            "distance_ms",
            "partial_midi",
        ],
        details,
    )
    return {"bars": len(results), "detected_attacks": len(details), "file": "analysis/bar-review.csv"}


def trace(root, tid, stem):
    s = Song(root)
    part = s.parts[tid]
    check(part, "empty track")
    check(all(i.b <= j.a for i, j in zip(part, part[1:])), "use one monophonic track per voice")
    out = []
    summary = []
    step = 0.01
    for r in part:
        start = s.seconds(r.a)
        duration = s.seconds(r.b) - start
        pad = 0.05
        x = excerpt(root, s.ref0 + start - pad, duration + 2 * pad, stem)
        times = np.arange(0, duration - 1e-8, step)
        if not len(times):
            continue
        freq = 440 * 2 ** ((r.midi - 69) / 12)
        bins = np.arange(-160, 161, 4)
        base = freq * 2 ** (bins / 1200)
        harms = np.arange(1, min(8, int(10000 / max(base))) + 1)
        check(len(harms) > 0, f"{r.id} outside singing range")
        length = 2 * round(np.clip(4.7 / freq, 0.019, 0.047) * SR)
        win = np.hanning(length)
        count = 8192
        freqs = (base[:, None] * harms[None, :]) * count / SR
        key = np.floor(freqs).astype(int)
        raw = []
        gain = []
        confidence = []
        for sec in times:
            t = round((sec + pad) * SR)
            clip = x[t - length // 2 : t + length // 2]
            z = np.abs(fft.rfft(clip * win, count))
            harmonics = z[key] + (z[key + 1] - z[key]) * (freqs - key)
            # Suppress an apparent low voice made exclusively from even harmonics.
            strength = np.sqrt((harmonics**2 / harms).sum(1))
            odd = np.sqrt((harmonics[:, ::2] ** 2 / harms[::2]).sum(1))
            score = (strength * 0.6 + odd * 0.4) * np.exp(-0.5 * (bins / 150) ** 2)
            i = score.argmax()
            peak = strength[i]
            ratio = peak / (np.linalg.norm(z) * math.sqrt(length / count) + 1.0e-8)
            reliable = min(1, ratio) * min(1, odd[i] / (peak + 0.00001) * 1.8) * min(1, peak / 0.09)
            raw.append(bins[i])
            gain.append(20 * math.log10(peak + 0.00001))
            confidence.append(reliable)
        conf = np.array(confidence)
        ok = (conf > 0.3) & (np.abs(raw) < 152)

        def moving(values, limit):
            if not np.any(ok):
                return np.zeros(len(times))
            a = np.interp(times, times[ok], np.asarray(values)[ok])
            return ndimage.gaussian_filter1d(a, 1.25).clip(-limit, limit)

        cents = moving(raw, 150)
        gains = moving(np.asarray(gain) - np.median(np.asarray(gain)[ok] if np.any(ok) else gain), 8)
        # Fade to the written note in stretches with no trustworthy pitch.
        factor = np.clip(ndimage.gaussian_filter1d(ok.astype(float), 3) * 1.5, 0, 1)
        for dt, c, g, p, w in zip(times, cents, gains, conf, factor):
            out.append([r.id, round(dt, 3), round(c * w, 2), round(g * w, 2), round(p, 3)])
        summary.append(
            [
                r.id,
                r.bar,
                r.midi,
                len(times),
                round(float(ok.mean()), 3),
                round(float(np.median(cents * factor)), 2),
                int(ok.mean() < 0.5),
            ]
        )
    table(
        s.root / "analysis" / ("trace-" + tid + ".csv"),
        ["id", "offset_s", "cents", "db", "confidence"],
        out,
    )
    table(
        s.root / "analysis" / ("quality-" + tid + ".csv"),
        ["id", "bar", "written", "frames", "usable_fraction", "median_cents", "check_pitch"],
        summary,
    )
    return {
        "track": tid,
        "notes": len(part),
        "points": len(out),
        "review_before_use": "analysis/trace-" + tid + ".csv -> controls/" + tid + ".csv",
    }


def draft(root, tid, stem="reference", low=38, high=92, poly=1, grid=4):
    """Coarse pitch proposals for one isolated part. Persist outside the canonical score."""
    s = Song(root, notes=False)
    check(
        tid in s.tracks and 0 <= low < high <= 112 and 1 <= poly <= 6 and grid in (2, 3, 4, 6, 8, 12),
        "check pitch/poly/grid values",
    )
    check(not s.kit(tid), "use attacks.csv and listening for unpitched instruments")
    recs = []
    for i in s.order:
        m = s.bars[i]
        count = m.length * grid
        check(count.denominator == 1, "choose a grid that divides each bar and pickup exactly")
        step = 60 / m.bpm / grid
        x = excerpt(root, s.ref0 + m.sec, s.seconds(m.b) - m.sec, stem)
        events = attack_indices(x)
        loudness = np.sqrt(np.mean(x * x)) + 0.000001
        padded = np.pad(x, (int(0.10 * SR), int(0.10 * SR)))
        active = {}
        free = set(range(1, poly + 1))

        def close(k, idx):
            j, lane, vel = active.pop(k)
            free.add(lane)
            recs.append(
                [
                    "draft_" + tid + "_" + str(len(recs) + 1),
                    tid,
                    lane,
                    i,
                    str(Q(j, grid)),
                    str(Q(idx - j, grid)),
                    k,
                    vel,
                    "",
                    "",
                    "",
                ]
            )

        for j in range(int(count)):
            mid = round(((j + 0.5) * step + 0.10) * SR)
            length = round(SR * np.clip(step * 0.5, 0.038, 0.098))
            seg = padded[mid - length : mid + length]
            top = []
            if np.std(seg) > max(loudness * 0.065, 0.0004):
                nfft = 16384
                z = np.abs(fft.rfft(seg * np.hanning(len(seg)), nfft))
                keys = np.arange(low, high + 1)
                harmonics = np.arange(1, 7)
                f = 440 * np.exp2((keys[:, None] - 69) / 12.0) * harmonics
                strength = np.interp(f, fft.rfftfreq(nfft, 1 / SR), z, right=0)
                levels = strength[:, 0] * 0.9 + (strength / np.power(harmonics, 1.2)).sum(1) * 0.5
                # Exclude weak fundamentals and obvious harmonics of a stronger tone.
                for id0 in np.argsort(-levels):
                    k = int(keys[id0])
                    if levels[id0] < 0.28 * levels.max() or strength[id0, 0] < 0.13 * np.max(
                        strength[:, 0]
                    ):
                        continue
                    if any(abs(k - v) < 2 or k - v in (12, 19, 24, 28, 31) for v in top):
                        continue
                    top.append(k)
                    if len(top) == poly:
                        break
            fresh = any(
                abs(t - j * step) < min(0.043, 0.4 * step) and strength0 > 0.36 for t, strength0 in events
            )
            for k in list(active):
                if k not in top or (fresh and j - active[k][0] > 1):
                    close(k, j)
            for k in top:
                if k in active:
                    continue
                lane = min(free)
                free.remove(lane)
                vel = int(np.clip(73 + 20 * np.log10(np.std(seg) / loudness + 0.0001), 34, 115))
                active[k] = (j, lane, vel)
        for k in list(active):
            close(k, int(count))
    recs.sort(key=lambda r: (r[3], Q(r[4]), r[2]))
    name = "draft-" + tid + ".csv"
    table(s.root / "analysis" / name, FIELDS, recs)
    return {
        "draft": "analysis/" + name,
        "proposals": len(recs),
        "review": "Check octaves, quiet notes, long ties, syncopation, rests, lyrics and articulations before merging.",
    }
