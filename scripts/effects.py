"""Blind effect *hypotheses*. Keep evidence and confounds; never import sound into synthesis."""

from pathlib import Path
import math, json
import numpy as np
from scipy import fft, signal as ss, ndimage as ndi
import soundfile as sf
from song import Song, RATE, table, save, check
from analysis import SR, excerpt

BANDS = [(35, 200), (200, 900), (900, 2600), (2600, 5200), (5500, 9000)]
METRICS = [
    "rms_db",
    "crest_db",
    "low_db",
    "body_db",
    "mid_db",
    "presence_db",
    "air_db",
    "air_ratio_db",
    "centroid_hz",
    "roll85_hz",
    "side_mid_db",
    "pan_db",
    "lr_correlation",
    "flatness_db",
]


def db(x):
    return 10 * np.log10(np.maximum(x, 1.0e-12))


def mid(x):
    return (x[:, 0] + x[:, 1]) * 0.5


def side(x):
    return (x[:, 0] - x[:, 1]) * 0.5


def energy(x):
    return np.mean(x * x, axis=0, dtype="d")


def flat(x):
    return float(np.mean(x * x, dtype="d"))


def logratio(a, b):
    return float(db(a) - db(b))


def metric(x):
    n = len(x)
    y = mid(x)
    z = side(x)
    lr = energy(x)
    w = np.hanning(n)
    spec = np.mean(abs(fft.rfft(x * w[:, None], axis=0)) ** 2, axis=1) * (2 / (n * np.sum(w * w)))
    hz = fft.rfftfreq(n, 1 / SR)
    bands = [spec[(hz >= a) & (hz < b)].sum() for a, b in BANDS]
    bright = logratio(bands[3] + bands[4], bands[1] + bands[2])
    take = (hz >= 200) & (hz <= 9800)
    f = hz[take]
    p = spec[take]
    # Magnitude weighting keeps quieter partials in the centroid.
    wgt = np.sqrt(p)
    center = np.dot(f, wgt) / max(1.0e-8, wgt.sum())
    roll = f[min(len(f) - 1, np.searchsorted(np.cumsum(wgt), 0.85 * wgt.sum()))]
    mean = lr.mean()
    return np.array(
        [
            db(mean),
            logratio(np.max(x * x), mean),
            *db(bands),
            bright,
            center,
            roll,
            logratio(flat(z), flat(y)),
            logratio(lr[1], lr[0]),
            np.mean(x[:, 0] * x[:, 1]) / max(1e-10, np.sqrt(lr.prod())),
            float(np.mean(db(p)) - db(np.mean(p))),
        ],
        float,
    )


def floats(a):
    return [round(float(i), 4) for i in a]


def stereo(x):
    check(x.ndim == 2 and x.shape[1] in (1, 2), "expected mono or stereo")
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x


def whiten(x):
    """Flatten wide spectral peaks so that pitch period is less often mistaken for echo."""
    n = len(x)
    w = np.hanning(n) ** 0.15
    z = fft.rfft(x * w)
    smooth = ndi.gaussian_filter1d(abs(z), max(2, int(14 * n / SR)))
    # Ignore very quiet bands and the low end, which are poor timing evidence.
    h = fft.rfftfreq(n, 1 / SR)
    out = fft.irfft(z / (smooth + 0.006 * smooth.max() + 1.0e-9) * ((h > 420) & (h < 10000)), n)
    return out.astype("f")


def taps(x, bpm):
    """Corroborate a lag in multiple disjoint direct/reflected windows."""
    n = len(x)
    minlag = round(0.037 * SR)
    maxlag = min(round(0.89 * SR), n // 2)
    if maxlag <= minlag or db(flat(x)) < -64:
        return []
    channels = [whiten(x[:, i]) for i in range(2)]
    stereo_ok = db(flat(side(x))) > db(flat(x)) - 29
    pairs = [(0, 0), (1, 1), (0, 1), (1, 0)] if stereo_ok else [(0, 0)]
    result = []
    for ai, bi in pairs:
        a, b = channels[ai], channels[bi]
        ca = np.r_[0.0, np.cumsum(a.astype("d") ** 2)]
        cb = np.r_[0.0, np.cumsum(b.astype("d") ** 2)]
        lags = np.arange(minlag, maxlag)
        numer = ss.correlate(b, a, mode="full", method="fft")[n - 1 + lags]
        norms = np.sqrt(np.maximum(0, ca[n - lags] * (cb[n] - cb[lags])))
        corr = numer / np.maximum(norms, 1e-8)
        picked = ss.find_peaks(abs(corr), height=0.058, distance=round(0.007 * SR), prominence=0.041)[0]
        for i in sorted(picked, key=lambda j: -abs(corr[j]))[:6]:
            lag = int(lags[i])
            rho = float(corr[i])
            width = round(0.088 * SR)
            around = abs(corr[max(0, i - 192) : i + 193])
            ratio = abs(rho) / (np.median(around) + 0.002)
            if ratio < 6.0:
                continue
            end = (n - lag) // width * width
            if end < width * 2:
                continue
            u = a[:end].reshape(-1, width)
            v = b[lag : lag + end].reshape(-1, width)
            weight = np.sum(u * u, 1)
            strength = np.sum(v * v, 1)
            present = (weight > 0.018 * weight.max()) & (strength > 0.002 * strength.max())
            vals = np.sum(u * v, 1) * np.sign(rho) / np.maximum(np.sqrt(weight * strength), 1e-9)
            hits = np.where(present & (vals > 0.125))[0]
            if len(hits) < 2:
                continue
            if "R" in ("LR"[ai], "LR"[bi]) and not stereo_ok:
                continue
            raw_a = x[:end, ai].reshape(-1, width)
            raw_b = x[lag : lag + end, bi].reshape(-1, width)
            fall = np.median(db(np.mean(raw_b[hits] ** 2, 1)) - db(np.mean(raw_a[hits] ** 2, 1)))
            beat = lag * bpm / (60 * SR)
            metrical = abs(beat * 12 - round(beat * 12)) < 0.045
            result.append(
                dict(
                    path="LR"[ai] + "LR"[bi],
                    ms=round(1000 * lag / SR, 3),
                    quarters=round(beat, 4),
                    correlation=round(rho, 4),
                    windows=int(len(hits)),
                    relative_db=round(float(fall), 2),
                    meter_collision=bool(metrical),
                    note="check repeated attacks" if metrical else "shared lag",
                )
            )
    return sorted(result, key=lambda r: -abs(r["correlation"]) * math.sqrt(r["windows"]))[:8]


def image_motion(x):
    """A moving inter-channel delay is a cue for modulation, panning or layered sources."""
    n = round(0.084 * SR)
    look = round(0.025 * SR)
    points = []
    if db(flat(side(x))) < db(flat(x)) - 31:
        return {}
    for i in range(0, len(x) - n, n // 2):
        w = x[i : i + n]
        if db(flat(w)) < -55:
            continue
        f = fft.rfft(w * np.hanning(n)[:, None], axis=0, n=2 * n)
        z = f[:, 1] * np.conj(f[:, 0])
        c = fft.irfft(z / (abs(z) + np.max(abs(z)) * 0.0002 + 1e-10), 2 * n)
        vals = np.r_[c[-look:], c[: look + 1]]
        vals[look - 14 : look + 15] = 0.0
        j = abs(vals).argmax()
        if abs(vals[j]) > 0.13:
            points.append([i / SR, (j - look) * 1000 / SR, float(vals[j])])
    if len(points) < 6:
        return {}
    t, v, c = np.asarray(points).T
    p10, p90 = np.quantile(v, [0.1, 0.9])
    step = np.median(abs(np.diff(v)))
    if step > 0.9 or p90 - p10 > 15:
        return {}
    return dict(
        short_lag_ms=round(float(np.median(v)), 3),
        spread_ms=round(float(p90 - p10), 3),
        windows=len(points),
        type="moving_short_delay" if p90 - p10 > 0.35 and step > 0.005 else "stationary_channel_offset",
    )


def decays(x):
    """Estimate local decay only after a peak free of a second attack. Never call this a room measurement."""
    hop = round(0.01 * SR)
    v = x[: len(x) // hop * hop]
    if len(v) < 24 * hop:
        return []
    z = v.reshape((-1, hop, 2))
    level = db(np.mean(z * z, axis=(1, 2))).clip(-110, 6)
    sm = ndi.gaussian_filter1d(level, 1.2)
    peaks = ss.find_peaks(sm, prominence=3.2, distance=16)[0]
    if np.argmax(sm[:10]) < 6:
        peaks = np.unique(np.r_[np.argmax(sm[:10]), peaks])
    parts = []
    for j in peaks:
        if sm[j] < max(-58, sm.max() - 25):
            continue
        end = min(len(sm), j + 95)
        line = sm[j:end]
        for t in range(5, len(line)):
            if line[t] > line[:t].min() + 2.25 or line[t] < -76:
                end = j + t
                break
        if end - j < 16:
            continue
        obs = sm[j:end] - sm[j]
        keep = (obs <= -3) & (obs >= -25)
        if keep.sum() < 11 or -min(obs) < 8:
            continue
        times = np.arange(end - j) * 0.01
        slope, b = np.polyfit(times[keep], obs[keep], 1)
        r = np.corrcoef(times[keep], obs[keep])[0, 1]
        if not np.isfinite(slope) or not np.isfinite(r) or slope >= -6 or r > -0.90:
            continue
        early = x[j * hop : (j + 5) * hop]
        late = x[(j + 10) * hop : end * hop]
        spread = lambda y: logratio(flat(side(y)), flat(mid(y)))
        width = spread(late) - spread(early)
        deep = -min(obs) >= 23 and r < -0.96
        parts.append(
            dict(
                start_s=round(j * 0.01, 4),
                span_ms=int((end - j) * 10),
                drop_db=round(float(-min(obs)), 2),
                decay_db_s=round(float(-slope), 2),
                side_growth_db=round(width, 2),
                fit=round(float(-r), 3),
                t60_proxy_s=round(float(-60 / slope), 3) if deep else None,
                type="diffuse_tail" if width > 2.5 and spread(late) > -26 else "decay_or_release",
            )
        )
    return parts


def line_fit(v):
    t = np.linspace(0, 1, len(v))
    if np.ptp(v) < 0.0001:
        return 0.0, 0.0
    a, b = np.polyfit(t, v, 1)
    r = np.corrcoef(t, v)[0, 1]
    return float(a), float(r)


def summarize_window(raw):
    valid = raw[:, 0] > max(-65, np.quantile(raw[:, 0], 0.85) - 35.0)
    a = raw[valid]
    if len(a) < 5 or len(a) < len(raw) * 0.61:
        return []
    filt = ndi.median_filter(a, (3, 1), mode="nearest")

    def measure(i):
        x = filt[:, i]
        if i in (8, 9):
            x = np.log2(np.maximum(x, 50))
        return line_fit(x)

    vol, rv = measure(0)
    tone, rt = measure(7)
    color, rc = measure(8)
    width, rw = measure(10)
    pan, rp = measure(11)
    findings = []

    def add(kind, delta, unit, r, why):
        findings.append(
            dict(kind=kind, change=round(delta, 3), unit=unit, trend=round(abs(r), 3), reason=why)
        )

    if (
        abs(tone) >= 4.5
        and abs(rt) >= 0.60
        and np.sign(tone) == np.sign(color)
        and abs(color) > 0.13
        and abs(rc) > 0.47
    ):
        add("brighten" if tone > 0 else "darken", tone, "dB", rt, "presence+air vs body & centroid")
    if abs(vol) > 4 and abs(rv) > 0.73:
        label = "swell" if vol > 0 else "fade"
        add(
            label,
            vol,
            "dB",
            rv,
            "level with stable tone" if abs(tone) < 2.3 else "level, timbre also varies",
        )
    if (
        abs(width) > 3.6
        and abs(rw) > 0.65
        and np.median(a[:, 10]) > -29
        and np.quantile(a[:, 10], 0.12) > -38
    ):
        add("widen" if width > 0 else "narrow", width, "dB", rw, "side vs mid")
    if abs(pan) > 2.5 and abs(rp) > 0.7:
        add("rightward" if pan > 0 else "leftward", pan, "dB", rp, "relative right/left level")
    return findings


def detect_trends(seq):
    """Compare local sweeps with transitions extending across several measures."""
    candidates = []
    starts = np.cumsum([0] + [len(r) for r in seq])
    data = np.vstack(seq)
    for j, row in enumerate(seq):
        w = len(row)
        spans = [
            (starts[j] + a, starts[j] + min(a + width, w))
            for width in [8, 16]
            if w > width
            for a in range(0, w - width + 1, width // 2)
        ]
        spans += [(starts[j], starts[j + bars]) for bars in [1, 2, 4, 8] if j + bars < len(starts)]
        for a, b in spans:
            if b - a < 6:
                continue
            for item in summarize_window(data[a:b]):
                item.update(i=int(a), end=int(b))
                candidates.append(item)
    # Keep a longer and a short event if both are justified, suppress near duplicates.
    kept = []
    for item in sorted(candidates, key=lambda z: -abs(z["change"]) * z["trend"]):
        a, b = item["i"], item["end"]
        if any(
            other["kind"] == item["kind"]
            and max(0, min(b, other["end"]) - max(a, other["i"]))
            > 0.54 * max(b - a, other["end"] - other["i"])
            for other in kept
        ):
            continue
        kept.append(item)
    return sorted(kept, key=lambda r: r["i"])


def chunks(x, m):
    # 8 observations per quarter note. At fast tempos use overlapping windows of at least 48 ms.
    count = max(1, round(float(m.length) * 8))
    win = max(round(0.048 * SR), round(len(x) / count))
    pad = win // 2
    z = np.pad(x, ((pad, pad), (0, 0)), mode="reflect")
    rows = [metric(z[i : i + win]) for i in np.floor((np.arange(count) + 0.5) * len(x) / count).astype(int)]
    return np.array(rows)


def trial(x, bar, sub):
    details = {"bar": bar.n, "meter": bar.meter, "offset_s": round(bar.sec, 5), "width": len(sub)}
    details["power_db"] = round(float(db(flat(x))), 2)
    ok = sub[:, 0] > max(-65, details["power_db"] - 30)
    details["active"] = round(float(np.mean(ok)), 4)
    med = np.median(sub[ok], axis=0) if ok.any() else np.median(sub, axis=0)
    details["metrics"] = dict(zip(METRICS, floats(med)))
    details["first_last"] = {}
    for key in ["rms_db", "air_ratio_db", "air_db", "side_mid_db", "pan_db", "centroid_hz", "crest_db"]:
        i = METRICS.index(key)
        start = np.median(sub[: min(4, len(sub)), i])
        z = sub[len(sub) // 3 :, i] if len(sub) > 2 else sub[:, i]
        last = np.median(z)
        details["first_last"][key] = round(float(last - start), 3)
    details["echoes"] = taps(x, bar.bpm)
    details["stereo"] = image_motion(x)
    details["tails"] = decays(x)
    details["pulse"] = pulsation(x, bar.bpm)
    details["comb"] = comb_track(x)
    return details


def read_mix(s, fp):
    z, rate = sf.read(fp, always_2d=True, dtype="float32")
    check(
        rate == RATE and len(z) >= s.lead(False) + s.cycle(),
        "use a clean master matching the full score clock",
    )
    y = z[s.lead(False) : s.lead(False) + s.cycle()]
    return ss.resample_poly(stereo(y), 1, 2, axis=0)


def process(s, raw):
    source = raw
    seq = []
    bars = []
    cells = []
    for n in range(1, s.n + 1):
        m = s.bars[n]
        t0 = m.sec
        t1 = s.seconds(m.b)
        y = source[round(t0 * SR) : round(t1 * SR)]
        bins = chunks(y, m)
        for j, row in enumerate(bins):
            sec = t0 + (t1 - t0) * j / len(bins)
            cells.append(
                [
                    n,
                    round(j * float(m.length) / len(bins), 5),
                    round(sec, 6),
                    round(sec + s.ref0, 6),
                    round(sec + s.lead(False) / RATE, 6),
                    round(sec + s.lead(True) / RATE, 6),
                    *floats(row),
                ]
            )
        seq.append(bins)
        bars.append(trial(y, m, bins))
    trends = detect_trends(seq)
    for z in trends:
        a, b = z.pop("i"), z.pop("end")
        c = cells[a]
        d = cells[b - 1]
        end = cells[b][2] if b < len(cells) else s.duration
        z.update(
            bar=c[0],
            at_q=c[1],
            last_bar=d[0],
            begin_s=c[2],
            end_s=round(end, 6),
            source_s=c[3],
            video_s=c[5],
        )
    return {"bars": bars, "trends": trends}, cells


def metric_bar(report, n, prop):
    row = report["bars"][n - 1]
    if prop == "power_db":
        return row[prop]
    return row["metrics"][prop]


def contrasts(report):
    """Local response vs previous bar and the same point two bars earlier."""
    fields = ["power_db", "air_ratio_db", "centroid_hz", "side_mid_db", "pan_db"]
    for n, row in enumerate(report["bars"], 1):
        for lag in [1, 2]:
            if n <= lag:
                continue
            row["delta_" + str(lag)] = {
                key: round(metric_bar(report, n, key) - metric_bar(report, n - lag, key), 3) for key in fields
            }
    return report


def pulsation(x, bpm):
    """Periodicity in a broad-band envelope. Flag direct-note confounds instead of assuming tremolo."""
    hop = round(0.01 * SR)
    n = len(x) // hop
    if n < 60:
        return {}
    y = x[: n * hop]
    bands = []
    for lo, hi in ((70, 340), (400, 2300), (2400, 8600)):
        filt = ss.sosfilt(ss.butter(2, [lo, hi], btype="band", fs=SR, output="sos"), y, axis=0)
        level = db(np.mean(filt.reshape(n, hop, 2) ** 2, axis=(1, 2)))
        if np.quantile(level, 0.75) < -60:
            continue
        sm = ndi.gaussian_filter1d(level.clip(-90, 6), 1.45)
        sm = sm - ndi.gaussian_filter1d(sm, 18)
        bands.append(sm)
    if len(bands) < 2:
        return {}
    avg = np.median(bands, axis=0)
    avg = avg - avg.mean()
    w = np.hanning(n)
    nfft = max(2048, fft.next_fast_len(n))
    amp = 2 * abs(fft.rfft(avg * w, nfft)) / w.sum()
    freq = fft.rfftfreq(nfft, 0.01)
    idx = np.where((freq >= max(1.25, 3 / (n * 0.01))) & (freq <= 11))[0]
    if len(idx) == 0:
        return {}
    j = idx[amp[idx].argmax()]
    ratio = amp[j] / (np.sqrt(np.mean(avg**2)) + 0.02)
    if amp[j] < 1.7 or ratio < 0.88:
        return {}
    rate = float(freq[j])
    wave = np.sin(2 * np.pi * rate * np.arange(n) * 0.01)
    quad = np.cos(2 * np.pi * rate * np.arange(n) * 0.01)
    ph = np.array([[np.dot(b, wave), np.dot(b, quad)] for b in bands])
    phase = np.linalg.norm((ph / np.maximum(1e-5, np.linalg.norm(ph, axis=1)[:, None])).mean(0))
    if phase < 0.82:
        return {}
    return dict(
        hz=round(rate, 3),
        depth_db=round(float(amp[j]), 2),
        band_agreement=round(float(phase), 3),
        period_q=round(bpm / 60 / rate, 4),
        type="regular_level_pulse",
    )


def comb_track(x):
    """Track a slowly moving, sub-12 ms cepstral peak in a broad, non-tonal signal."""
    w = round(0.072 * SR)
    hop = w // 3
    if len(x) < 8 * hop:
        return {}
    h = np.hanning(w)
    measured = []
    z = mid(x)
    for k in range(0, len(z) - w, hop):
        piece = z[k : k + w]
        if db(flat(piece)) < -55:
            continue
        mag = np.abs(fft.rfft(piece * h))
        logmag = np.log(mag + 0.0006 * mag.max() + 1.0e-9)
        # A nearly sinusoidal source creates misleading pitch-period peaks.
        if np.exp(np.mean(logmag)) / (np.mean(mag) + 1.0e-7) < 0.071:
            continue
        cc = fft.irfft(logmag, w)
        first = round(0.0009 * SR)
        last = round(0.012 * SR)
        val = abs(cc[first:last])
        j = first + int(np.argmax(val))
        level = val.max()
        if level < 0.083 or level < 5 * np.median(val):
            continue
        measured.append((k, j))
    if len(measured) < 9:
        return {}
    x0, q0 = np.array(measured).T
    lo, hi = np.quantile(q0, [0.12, 0.88]) * 1000 / SR
    regular = (np.diff(x0) < 3 * hop) & (abs(np.diff(q0)) <= round(0.00042 * SR))
    if regular.mean() < 0.6 or hi - lo < 0.38:
        return {}
    return dict(
        low_ms=round(float(lo), 3),
        high_ms=round(float(hi), 3),
        hits=len(x0),
        smooth_fraction=round(float(regular.mean()), 3),
        type="varying_comb_or_pitch",
    )


LABELS = {
    "brighten": "高域が開く",
    "darken": "高域が閉じる",
    "swell": "音量上昇",
    "fade": "音量下降",
    "widen": "左右が広がる",
    "narrow": "中央に寄る",
    "rightward": "右寄りへ",
    "leftward": "左寄りへ",
}


def publish(subject, data, series, path):
    frame_labels = ["bar", "at_q", "body_s", "source_s", "clean_s", "video_s", *METRICS]
    table(path / (subject + "-frames.csv"), frame_labels, series)
    fields = "bar at_q last_bar source_s video_s begin_s end_s kind change unit trend reason".split()
    table(
        path / (subject + "-changes.csv"),
        ["判定候補", *fields],
        [[LABELS[t["kind"]], *[t[f] for f in fields]] for t in data["trends"]],
    )
    table(
        path / (subject + "-echo.csv"),
        [
            "bar",
            "path",
            "ms",
            "quarters",
            "correlation",
            "windows",
            "relative_db",
            "meter_collision",
            "note",
        ],
        [[b["bar"], *e.values()] for b in data["bars"] for e in b["echoes"]],
    )
    table(
        path / (subject + "-decay.csv"),
        [
            "bar",
            "start_s_in_bar",
            "span_ms",
            "drop_db",
            "decay_db_s",
            "side_growth_db",
            "fit",
            "t60_proxy_s",
            "type",
        ],
        [[b["bar"], *e.values()] for b in data["bars"] for e in b["tails"]],
    )
    return dict(
        bars=len(data["bars"]),
        observations=len(series),
        changes=len(data["trends"]),
        echo_candidates=sum(len(b["echoes"]) for b in data["bars"]),
        decay_candidates=sum(len(b["tails"]) for b in data["bars"]),
    )


# Reporting thresholds are triage values, not perceptual or statistical significance.
CHECK_FIELDS = {
    "power_db": (1.5, "音量"),
    "air_ratio_db": (1.8, "高域比"),
    "side_mid_db": (1.5, "左右の広がり"),
    "pan_db": (1.5, "左右の音量差"),
}
SLOPE_FIELD = {
    "darken": "air_ratio_db",
    "brighten": "air_ratio_db",
    "swell": "rms_db",
    "fade": "rms_db",
    "narrow": "side_mid_db",
    "widen": "side_mid_db",
    "leftward": "pan_db",
    "rightward": "pan_db",
}
STATUS = {
    "similar": "同じ傾向",
    "weaker": "変化が小さい",
    "stronger": "変化が大きい",
    "opposite": "逆方向",
    "irregular": "変化が不規則",
    "uncertain": "比較保留",
}


def sustained(ref, perf, gain):
    """Find consistent offsets. Do not let large one-bar errors average away."""
    check(len(ref["bars"]) == len(perf["bars"]), "different bar clocks")
    entries = []
    for key, (threshold, name) in CHECK_FIELDS.items():
        group = []

        def close():
            if not group or (len(group) == 1 and abs(group[0][1]) < 2 * threshold):
                return
            nums, v = zip(*group)
            entries.append(
                dict(
                    metric=key,
                    label=name,
                    bar=nums[0],
                    last_bar=nums[-1],
                    low_db=round(min(v), 3),
                    high_db=round(max(v), 3),
                    mean_db=round(float(np.mean(v)), 3),
                    threshold_db=threshold,
                    largest_bar=nums[int(np.argmax(np.abs(v)))],
                )
            )

        for i, (a, b) in enumerate(zip(ref["bars"], perf["bars"]), 1):
            av = metric_bar(ref, i, key)
            bv = metric_bar(perf, i, key) + (gain if key == "power_db" else 0)
            d = float(bv - av)
            # Stereo balance is undefined for a muted channel or a near-mono image.
            usable = (
                min(a["active"], b["active"]) >= 0.25
                and min(a["power_db"], b["power_db"]) > -65
                and (key != "side_mid_db" or min(av, bv) > -35)
                and (key != "pan_db" or max(abs(av), abs(bv)) < 35)
            )
            if not usable or abs(d) < threshold or (group and group[-1][1] * d < 0):
                close()
                group = []
            if usable and abs(d) >= threshold:
                group.append((i, d))
        close()
    return sorted(entries, key=lambda e: (e["bar"], e["metric"]))


def sweep_fit(u, v, kind):
    """Compare changes on the identical clock, even if the second detector didn't fire."""
    check(u.shape == v.shape, "unequal comparison windows")
    i = METRICS.index(SLOPE_FIELD[kind])
    ok = np.ones(len(u), dtype=bool)
    for x in [u, v]:
        ok &= x[:, 0] > max(-65, np.quantile(x[:, 0], 0.85) - 35.0)
        if i == 10:
            ok &= x[:, 10] > -38.0
        if i == 11:
            ok &= abs(x[:, 11]) < 35.0
    empty = dict(
        shared=round(float(np.mean(ok)), 3),
        ref_db=None,
        perf_db=None,
        error_db=None,
        ref_fit=None,
        perf_fit=None,
        status="uncertain",
    )
    if ok.sum() < 5 or ok.mean() < 0.61:
        return empty
    axis = np.linspace(0, 1, len(u))[ok]

    def fit(y):
        y = ndi.median_filter(y[ok, i], 3, mode="nearest")
        if np.ptp(y) < 0.0001:
            return 0.0, 0.0
        return float(np.polyfit(axis, y, 1)[0]), float(np.corrcoef(axis, y)[0, 1])

    a, ra = fit(u)
    b, rb = fit(v)
    # Censor a weak reference trend after mutual silence masking.
    if abs(ra) < 0.45 or abs(a) < 2:
        return empty
    if b * a < 0 and abs(b) >= max(1.5, 0.35 * abs(a)) and abs(rb) > 0.43:
        code = "opposite"
    elif abs(b) < 0.60 * abs(a) and abs(a - b) > 1.25:
        code = "weaker"
    elif abs(rb) < 0.40 or a * b <= 0:
        code = "irregular"
    elif abs(b) > 1.45 * abs(a) and abs(a - b) > 1.25:
        code = "stronger"
    else:
        code = "similar"
    return dict(
        shared=empty["shared"],
        ref_db=round(a, 3),
        perf_db=round(b, 3),
        error_db=round(b - a, 3),
        ref_fit=round(ra, 3),
        perf_fit=round(rb, 3),
        status=code,
    )


def paired_review(reports, timeline, gain, path):
    ref, perf = reports["reference"], reports["performance"]
    runs = sustained(ref, perf, gain)
    raw = np.array(timeline["reference"], dtype=float)
    alt = np.array(timeline["performance"], dtype=float)
    check(raw.shape == alt.shape and np.allclose(raw[:, :6], alt[:, :6]), "unmatched comparison clock")
    # Boundaries can come from any position within the bar, including a triplet.
    stamp = raw[:, 2]
    for r in runs:
        j = int(np.searchsorted(raw[:, 0], r["bar"]))
        r.update(source_s=float(raw[j, 3]), video_s=float(raw[j, 5]))
    fields = (
        "label metric bar last_bar source_s video_s mean_db low_db high_db threshold_db largest_bar".split()
    )
    table(path / "differences.csv", fields, [[r[k] for k in fields] for r in runs])
    rows = []
    for e in ref["trends"]:
        a, b = np.searchsorted(stamp, [e["begin_s"], e["end_s"]])
        tag = sweep_fit(raw[a:b, 6:], alt[a:b, 6:], e["kind"])
        tag["description"] = STATUS[tag["status"]]
        e["comparison"] = tag
        rows.append({"label": LABELS[e["kind"]], **e, **tag})
    fields = (
        "label bar at_q last_bar source_s video_s begin_s end_s kind description status "
        "ref_db perf_db error_db ref_fit perf_fit shared"
    ).split()
    table(path / "sweep-comparison.csv", fields, [[r[k] for k in fields] for r in rows])
    return runs


def audit(root, stem="reference", mix=None):
    s = Song(root, notes=False)
    check(stem and all(ch.isalnum() or ch in "_-" for ch in stem), "invalid stem name")
    path = s.root / "analysis" / ("effects-" + stem + ("-compare" if mix else ""))
    path.mkdir(parents=True, exist_ok=True)
    parts = {"reference": stereo(excerpt(s.root, s.ref0, s.duration, stem=stem, mono=False))}
    if mix:
        parts["performance"] = read_mix(s, mix)
    reports = {}
    summaries = {}
    timeline = {}
    for label, x in parts.items():
        rep, cells = process(s, x)
        reports[label] = contrasts(rep)
        timeline[label] = cells
        summaries[label] = publish(label, rep, cells, path)

    def global_db(x):
        return db(flat(x))

    offset = global_db(parts["reference"]) - global_db(parts["performance"]) if mix else 0.0
    total = np.array(
        [
            [
                row["power_db"],
                *[
                    row["metrics"][q]
                    for q in ["air_ratio_db", "centroid_hz", "side_mid_db", "pan_db", "crest_db"]
                ],
            ]
            for row in reports["reference"]["bars"]
        ]
    )
    fields = ["level_db", "treble_ratio_db", "centroid_hz", "side_mid_db", "right_left_db", "crest_db"]
    extra = []
    if mix:
        second = np.array(
            [
                [
                    row["power_db"] + offset,
                    *[
                        row["metrics"][q]
                        for q in ["air_ratio_db", "centroid_hz", "side_mid_db", "pan_db", "crest_db"]
                    ],
                ]
                for row in reports["performance"]["bars"]
            ]
        )
        extra = np.column_stack((second, second - total)).tolist()
    review = []
    for j, row in enumerate(reports["reference"]["bars"]):
        m = s.bars[j + 1]
        diff = row["first_last"]
        events = [
            LABELS[k["kind"]] for k in reports["reference"]["trends"] if k["bar"] <= j + 1 <= k["last_bar"]
        ]
        trend = "・".join(dict.fromkeys(events))
        values = [
            j + 1,
            m.meter,
            round(m.sec + s.ref0, 6),
            round(m.sec + s.lead(False) / RATE, 6),
            round(m.sec + s.lead(True) / RATE, 6),
            *floats(total[j]),
            diff["rms_db"],
            diff["air_ratio_db"],
            diff["side_mid_db"],
            trend,
            len(row["echoes"]),
            len(row["tails"]),
            row["pulse"].get("hz", ""),
            row["comb"].get("low_ms", ""),
            row["comb"].get("high_ms", ""),
        ]
        if mix:
            values += floats(extra[j])
        review.append(values)
    table(
        path / "bars.csv",
        [
            "bar",
            "meter",
            "source_s",
            "clean_s",
            "video_s",
            *fields,
            "within_volume_db",
            "within_brightness_db",
            "within_width_db",
            "review",
            "echo_candidates",
            "decays",
            "pulse_hz",
            "comb_min_ms",
            "comb_max_ms",
        ]
        + (["matched_" + i for i in fields] + ["performance_minus_ref_" + i for i in fields] if mix else []),
        review,
    )
    meta = {
        "title": s.title,
        "stem": stem,
        "rate": SR,
        "body_s": s.duration,
        "source_s": s.ref0,
        "clean_s": s.lead(False) / RATE,
        "video_s": s.lead(True) / RATE,
        "matched_gain_db": round(float(offset), 4),
    }
    if mix:
        meta["differences"] = paired_review(reports, timeline, offset, path)
    result = {"meta": meta, "results": reports, "counts": summaries}
    save(path / "analysis.json", result)
    render_report(path, meta, reports, timeline)
    return {
        "output": str(path),
        "counts": summaries,
        "level_alignment_db": round(float(offset), 2),
        "flagged_regions": len(meta["differences"]) if mix else None,
    }


def render_report(path, meta, reports, timeline):
    focus = ["rms_db", "air_ratio_db", "centroid_hz", "side_mid_db", "pan_db", "crest_db"]
    samples = {}
    for key, values in timeline.items():
        samples[key] = [
            [row[0], row[1], row[3], row[5], *[round(row[6 + METRICS.index(m)], 3) for m in focus]]
            for row in values
        ]
    data = {"meta": meta, "reports": reports, "samples": samples, "names": LABELS}
    t = Path(__file__).with_name("effect-report.html").read_text(encoding="utf-8")
    t = t.replace(
        "/*DATA*/",
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"),
    )
    (path / "index.html").write_text(t, encoding="utf-8")
