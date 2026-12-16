"""Offline DiffSinger renderer for CHiAKi v1.8.1.
Input is a set of syllables, durations and a numeric performance curve in MIDI
semitones. Neither microphone input nor any external song audio is used here.
Obtain the unaltered voice separately under its terms. See references/voices.md.
"""

from pathlib import Path
import json
import numpy as np
import onnxruntime as rt
from scipy.signal import resample_poly

HOP = 512
NATIVE = 44100
PERIOD = HOP / NATIVE


def f32(y):
    return np.asarray(y, "float32")


def seq64(y):
    return np.array([y], dtype="int64")


def spk(file, n):
    return np.broadcast_to(np.fromfile(file, dtype="<f4").reshape((1, 1, 384)), (1, n, 384)).copy()


def read(p):
    return json.loads(p.read_text())


class SingingVoice:
    inputs = (
        "files/linguistic-variance.onnx",
        "files/variance.onnx",
        "files/acoustic.onnx",
        "dsvocoder/chiaki_vocoder_2026.12.1.onnx",
        "files/phonemes.json",
        "files/phonemes-variance.json",
        "files/languages.json",
        "dsvariance/embeds/chiaki.emb",
        "embeds/chiaki.emb",
    )

    def __init__(self, base, threads=3):
        self.home = Path(base)
        root = self.home
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.log_severity_level = 3
        rt.set_seed(730)

        def load(p):
            return rt.InferenceSession(str(root / p), sess_options=opts, providers=["CPUExecutionProvider"])

        self.linguistic = load("files/linguistic-variance.onnx")
        self.variance = load("files/variance.onnx")
        self.acoustic = load("files/acoustic.onnx")
        self.vocoder = load("dsvocoder/chiaki_vocoder_2026.12.1.onnx")
        self.words = read(root / "files/phonemes.json")
        self.varwords = read(root / "files/phonemes-variance.json")
        self.langs = read(root / "files/languages.json")

    def render(self, ph, durations, keys, sex=-1.7, force=0.5, air=-1.8, rate=1.0, steps=20, depth=0.3):
        n = sum(durations)
        assert n == len(keys) and len(ph) == len(durations)
        assert min(durations) > 0
        feats = seq64(durations)
        languages = seq64([self.langs.get(item.split("/")[0], 0) for item in ph])
        text = {"tokens": seq64([self.varwords[x] for x in ph]), "languages": languages, "ph_dur": feats}
        hidden = self.linguistic.run(None, text)[0]
        variance_input = dict(
            encoder_out=hidden,
            ph_dur=feats,
            pitch=f32([keys]),
            breathiness=np.zeros((1, n), "f"),
            tension=np.zeros((1, n), "f"),
            retake=np.ones((1, n, 2), "bool"),
            spk_embed=spk(self.home / "dsvariance/embeds/chiaki.emb", n),
            steps=np.array(40, "int64"),
        )
        breath, tension = self.variance.run(None, variance_input)
        f0 = f32([440 * np.exp2((np.asarray(keys) - 69) / 12)])
        zeros = np.zeros((1, n), "f")
        spec_input = dict(
            tokens=seq64([self.words[x] for x in ph]),
            languages=languages,
            durations=feats,
            f0=f0,
            tension=f32(tension + force),
            breathiness=f32(breath + air),
            gender=f32(zeros + sex),
            velocity=f32(zeros + rate),
            spk_embed=spk(self.home / "embeds/chiaki.emb", n),
            depth=f32(depth),
            steps=np.array(steps, "int64"),
        )
        mel = self.acoustic.run(None, spec_input)[0]
        waveform = self.vocoder.run(None, {"mel": mel, "f0": f0})[0][0]
        assert len(waveform) == n * HOP and np.isfinite(waveform).all()
        return waveform


def sing_phrase(voice, duration, phonemes, pitch, shift=4, lang="it", steps=20, pre=0, post=0, **style):
    """All phonemes are scheduled *inside* the owning note. SP fills spare frames.
    Acoustically high registers can be voiced slightly lower and transposed back.
    Stretch the rendered time by exactly the inverse amount before resampling.
    """
    factor = 2 ** (shift / 12.0)
    left = max(24, int(np.ceil(pre / 48000 * factor / PERIOD)) + 2)
    right = max(23, int(np.ceil(post / 48000 * factor / PERIOD)) + 2)
    center = round(duration * factor / PERIOD)
    frames = center + left + right
    t = (np.arange(frames) + 0.5 - left) * PERIOD / factor
    keys = pitch(t.clip(0, duration)) - shift
    segments = []
    k = 0
    for a, b, s in phonemes:
        first = left + round(a * factor / PERIOD)
        end = left + round(b * factor / PERIOD)
        assert first >= k and end > first
        if first > k:
            segments.append(("SP", first - k))
        segments.append((lang + "/" + s, end - first))
        k = end
    if k < frames:
        segments.append(("SP", frames - k))
    ph, ds = zip(*segments)
    raw = voice.render(ph, ds, keys, steps=steps, **style)
    samples = round(duration * 48000)
    # Resample once, preserving the exact start of the score and correcting
    # for a fractional last frame. Keep requested consonant/breath margins from this take.
    from fractions import Fraction

    ratio = Fraction(48000 / (NATIVE * factor)).limit_denominator(2048)
    pitched = resample_poly(raw, ratio.numerator, ratio.denominator, window=("kaiser", 10))
    offset = round(left * HOP * float(ratio))
    return pitched[offset - pre : offset + samples + post].astype("f")
