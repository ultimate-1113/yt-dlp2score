"""Reproducible score, listening and screen regressions. No user media or network needed."""

from pathlib import Path
from base64 import b64decode
import io
import json
import shutil
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import soundfile as sf

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME / "scripts"))
from analysis import inspect, trace
from build import timed_score
from engines import Bank, play, sample
from movie import Film, lap_clock, meters
from mix import PCM, active, chain, fx, read_pcm
from notation import xml
from scoreflow import parser, run
from song import Song, RATE, load, rows, save
from spectrum import measure
from verify import validate


def command(*args):
    return run(parser().parse_args([str(v) for v in args]))


def project(root):
    p = root / "input"
    shutil.copytree(HOME / "examples/mini", p)
    cfg = load(p / "song.json")
    cfg.update(
        repeat_from=3,
        work="練習曲",
        sections={"1": "A 導入", "3": "C 再現", "4": "D"},
        groups=[dict(id="duo", name="二重奏", tracks=["keys", "reed"])],
        output_numbers={"kit": 7, "duo": 12},
    )
    save(p / "song.json", cfg)
    return Song(p)


class SmallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.s = project(self.base)
        self.p = self.s.root

    def test_bar_clock_and_partial_last_traversal(self):
        s = self.s
        start = s.lead(True)
        self.assertEqual(lap_clock(s, 0, 1), (0, s.cycle()))
        self.assertEqual(lap_clock(s, 2, start + s.cycle()), (0, 4 * RATE))
        self.assertEqual(lap_clock(s, 3, start + s.body_frames(3) + 123), (4 * RATE, 4 * RATE))
        self.assertTrue(all(e[0] == 1 or s.byid[e[1]].bar >= 3 for e in s.times(3)))
        # A 1.6 s count, one full 121.6 s pass, then 96 s returns including a cut in the sixth.
        cfg = dict(
            title="Test",
            tracks=[dict(id="v", kind="synth", name="V")],
            bpm=150,
            meters=["4/4*76"],
            repeat_from=17,
        )
        save(self.p / "song.json", cfg)
        s = Song(self.p, notes=False)
        self.assertEqual(s.laps_for(600 * RATE), 6)
        for lap in range(2, 7):
            i = s.lead(True) + s.body_frames(lap - 1)
            self.assertEqual(s.laps_for(i), lap - 1)
            self.assertEqual(s.laps_for(i + 1), lap)
            self.assertEqual(lap_clock(s, lap, i), (0, 96 * RATE))
        elapsed, duration = lap_clock(s, 6, 600 * RATE - 1)
        self.assertEqual(duration, 96 * RATE)
        # With the count-in, bar 75 would start exactly at the excluded end time.
        self.assertEqual(s.loc((s.cycle() - s.period() + elapsed) / RATE)[0], 74)
        self.assertEqual(s.sample(s.bars[75].a) + s.lead(True) + 5 * s.period(), 600 * RATE)
        endfile = self.base / "cut.musicxml"
        # At an exact stop don't announce a fictitious extra beat.
        cfg.update(bpm=120, meters=["4/4*4"], repeat_from=2)
        save(self.p / "song.json", cfg)
        (self.p / "notes.csv").write_text(
            "id,track,lane,bar,at,dur,midi,vel,phones,lyric,art\na,v,1,1,0,1,60,70,,,\n"
        )
        s = Song(self.p)
        self.assertEqual(timed_score(s, endfile, 12, fade=0), 2)
        text = endfile.read_text()
        self.assertIn("Pass 2: end of m. 2", text)
        self.assertIn("last: stop", text)
        self.assertNotIn("beat 5", text)

    def test_return_can_be_shorter_than_room_tail(self):
        cfg = self.s.cfg
        cfg.pop("tail_q")
        cfg.update(tail_s=4.0, repeat_from=4)
        save(self.p / "song.json", cfg)
        s = Song(self.p)
        n = s.lead(False) + s.cycle()
        a = np.zeros((n + s.tail_frames(), 2), "i")
        b = np.zeros((s.period() + s.tail_frames(), 2), "i")
        a[n:] = 1
        b[:, 0] = 3
        target = np.zeros((len(a) + 4 * s.period(), 2), "i")
        target[: len(a)] = a
        for j in range(4):
            i = n + j * s.period()
            target[i : i + len(b)] += b
        np.testing.assert_array_equal(np.concatenate(list(chain(s, a, b, 5))), target)

    def test_natural_and_gated_rest(self):
        s = self.s
        k = "reed"
        end = s.lead(False) + s.sample(s.byid["r7"].b)

        def signal():
            return fx(s, k, play(s, k, Bank()), active(s, s.parts[k]))

        free = signal()
        s.tracks[k]["rest_mode"] = "gate"
        gated = signal()
        self.assertGreater(np.max(abs(free[end : end + 2400])), 0.001)
        self.assertFalse(gated[end : end + 2400].any())
        self.assertFalse(free[-1].any())

    def test_pdf_has_return_in_score_even_if_top_part_rests(self):
        import pymupdf
        from notation import pdf
        from verify import inspect_pdf

        cfg = self.s.cfg
        cfg["meters"].append("4/4*20")
        save(self.p / "song.json", cfg)
        s = Song(self.p)
        score = self.base / "ensemble.musicxml"
        printed = score.with_suffix(".pdf")
        xml(s, list(s.tracks), score, 3)
        pdf(s, list(s.tracks), score, printed, 3)
        with pymupdf.open(printed) as doc:
            inspect_pdf(s, doc, 3)
            self.assertTrue(doc[-1].search_for("Fine"))
            # The heading still says "x 3". Removing the direction itself must fail read-back.
            page = doc[-1]
            page.add_redact_annot(page.search_for("Fine")[0])
            page.apply_redactions()
            with self.assertRaisesRegex(ValueError, "missing printed"):
                inspect_pdf(s, doc, 3)

    def test_voice_controls_in_monophonic_trace(self):
        (self.p / "analysis").mkdir()
        s = self.s
        sr = 24000
        tm = np.arange(11 * sr) / sr
        y = 0.2 * np.sin(2 * np.pi * 330 * tm + 0.2 * np.sin(2 * np.pi * 5.8 * tm))
        sf.write(self.p / "analysis/reference.flac", np.column_stack([y, -y]), sr)
        trace(self.p, "reed", "reference", "side", "test")
        data = list(rows(self.p / "analysis/quality-reed-test.csv"))
        self.assertEqual(len(data), len(s.parts["reed"]))
        self.assertIn("usable_fraction", data[0])
        self.assertIn("high_after_db", data[0])
        self.assertFalse((self.p / "controls").exists())
        with self.assertRaisesRegex(ValueError, "stem"):
            trace(self.p, "reed", "../anything")

    def test_both_attack_directions_including_pickup(self):
        (self.p / "analysis").mkdir()

        def hits(sr, times):
            buf = np.zeros(sr * 11)
            t = np.arange(round(sr * 0.08)) / sr
            for tm in times:
                i = round(sr * tm)
                buf[i : i + len(t)] = 0.7 * np.sin(2 * np.pi * 1600 * t) * np.exp(-50 * t)
            return np.column_stack([buf, buf])

        sf.write(self.p / "analysis/reference.flac", hits(24000, [0.4, 1.4, 4.5]), 24000)
        sf.write(self.base / "rep.flac", hits(RATE, [1.41, 3.0, 4.5]), RATE, subtype="PCM_24")
        result = inspect(self.p, self.base / "rep.flac")
        self.assertEqual(result["bars"], 4)
        self.assertTrue(result["pickup"])
        self.assertEqual(result["reviewed_rows"], 5)
        data = list(rows(self.p / "analysis/attack-check.csv"))
        self.assertTrue(any(r["bar"] == "0" and r["listen_for"] == "source_only" for r in data))
        self.assertTrue(any(r["bar"] == "2" and r["listen_for"] == "performance_only" for r in data))
        self.assertGreaterEqual(result["listen_for"]["paired"], 2)

    def test_sample_round_robin_and_anti_alias(self):
        # Speed up a one-shot by an octave. A 16 kHz partial would otherwise fold into 16 kHz.
        bank = self.base / "bank"
        bank.mkdir()
        t = np.arange(RATE) / RATE
        entries = []
        for i in range(2):
            filename = f"sample{i}.wav"
            entries.append(dict(file=filename, midi=60))
            sf.write(
                bank / filename, 0.4 * (np.sin(2 * np.pi * 430 * t) + np.cos(2 * np.pi * 16000 * t)), RATE
            )
        save(
            bank / "bank.json",
            {"test": dict(type="sample", credit="synthetic", license="test", samples=entries)},
        )
        voice = dict(id="reed", kind="sample", bank="test")
        engine = Bank(bank)
        note = self.s.byid["r1"]
        data = sample(engine, voice, note, t[:16000], 1.0, False)
        spectrum = abs(np.fft.rfft(data[2400:12000]))
        self.assertLess(spectrum[3200], spectrum[172] * 0.002)
        self.assertEqual(engine.choice(entries, note), entries[0])
        sample(engine, voice, self.s.byid["r6"], t[:16000], 1.0, False)
        self.assertEqual(engine.choice(entries, self.s.byid["r6"]), entries[1])
        self.assertEqual(engine.choice(entries, note), entries[0])
        self.assertEqual(engine.report(self.s)["samples"][note.id]["shift"], 12)

    def test_spectrum_scopes_silence_and_nyquist(self):
        cfg = dict(
            title="Tone",
            tracks=[dict(id="v", name="V", kind="synth")],
            bpm=120,
            meters=["4/4*2"],
            repeat_from=2,
            sections={"1": "A", "2": "B"},
        )
        save(self.p / "song.json", cfg)
        a = self.p / "analysis"
        a.mkdir()
        sec = np.arange(6 * RATE) / RATE
        x = 0.3 * np.sin(2 * np.pi * 440 * sec)
        for f in [a / "reference48.flac", self.base / "copy.flac"]:
            sf.write(f, x, RATE)
        result = measure(self.p, self.base / "copy.flac", laps=2, bars="2", per_bar_hz=True)
        self.assertEqual(result["bins"], 3410)
        self.assertEqual(result["all"]["overlap_pct"], 100.0)
        self.assertEqual(result["all"]["peak_f1_pct"], 100.0)
        folder = a / "spectrum"
        self.assertEqual(sum(1 for _ in rows(folder / "bar-frequencies.csv")), 6820)
        data = list(rows(folder / "bars.csv"))
        self.assertEqual([(v["pass"], v["bar"]) for v in data], [("1", "1"), ("1", "2"), ("2", "2")])
        self.assertEqual(load(folder / "summary.json")["areas"]["section-2"]["within_3db_pct"], 100.0)
        altered = x.copy()
        altered[2 * RATE :] = 0.3 * np.sin(2 * np.pi * 930 * sec[2 * RATE :])
        sf.write(self.base / "modified.flac", altered, RATE)
        changed = measure(self.p, self.base / "modified.flac", laps=2, bars="2", tag="changed")
        self.assertLess(changed["focus"]["overlap_pct"], 5)
        self.assertLess(changed["focus"]["peak_f1_pct"], 5)
        (a / "reference48.flac").rename(self.base / "full.flac")
        sf.write(a / "reference.flac", np.zeros(3 * RATE), RATE // 2)
        sf.write(self.base / "copy.flac", np.zeros_like(sec), RATE)
        blank = measure(self.p, self.base / "copy.flac")
        self.assertIsNone(blank["all"]["overlap_pct"])
        self.assertIsNone(blank["all"]["peak_f1_pct"])
        self.assertEqual(load(folder / "summary.json")["high_exclusive_hz"], 12000)
        self.assertEqual(list(rows(folder / "bar-frequencies.csv")), [])

    def test_reject_bad_bar_and_group(self):
        cfg = self.s.cfg
        cfg["repeat_from"] = 5
        save(self.p / "song.json", cfg)
        with self.assertRaisesRegex(ValueError, "repeat_from"):
            Song(self.p)
        cfg["repeat_from"] = 1
        cfg["groups"][0]["tracks"] = ["reed", "reed"]
        save(self.p / "song.json", cfg)
        with self.assertRaisesRegex(ValueError, "distinct"):
            Song(self.p)


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        s = project(cls.base)
        (s.root / "analysis").mkdir()
        (s.root / "analysis/reference.flac").write_bytes(b"must not be read")
        cls.folder = cls.base / "release"
        command(
            "build",
            s.root,
            "--out",
            cls.folder,
            "--video",
            "none",
            "--laps",
            "1,2",
            "--diagnostics",
            "--no-pdf",
        )
        cls.s = Song(cls.folder / "project")

    def test_fixed_gain_no_other_stem_modulation(self):
        s = self.s
        values = list(rows(self.folder / "levels.csv"))
        self.assertEqual(len({e["fixed_gain"] for e in values}), 1)
        gain = float(values[0]["fixed_gain"])
        solo = fx(s, "reed", play(s, "reed", Bank()), active(s, s.parts["reed"]))
        expected = np.rint(solo.astype("d") * (gain * PCM)).astype("i")
        np.testing.assert_array_equal(read_pcm(self.folder / "master/reed.flac"), expected)
        for v in values:
            self.assertLessEqual(float(v["first_peak_dbtp_4x"]), float(v["peak_dbtp_4x"]) + 0.001)
        for laps in (1, 2):
            dest = self.folder / f"{laps}x/audio"
            parts = {k: read_pcm(dest / (k + ".flac")) for k in s.labels}
            self.assertEqual(len(parts["ensemble"]), s.lead(False) + s.body_frames(laps) + s.tail_frames())
            np.testing.assert_array_equal(parts["duo"], parts["keys"] + parts["reed"])
            np.testing.assert_array_equal(parts["ensemble"], parts["duo"] + parts["kit"])
        # At the return both the tail of the first pass and a fresh loop must be present.
        cut = s.lead(False) + s.cycle()
        for k in s.tracks:
            first = read_pcm(self.folder / "master" / (k + ".flac"))
            new = read_pcm(self.folder / "master/loop" / (k + ".flac"))
            np.testing.assert_array_equal(
                parts[k][cut : cut + s.tail_frames()], first[cut:] + new[: s.tail_frames()]
            )

    def test_parts_include_real_return_and_carry(self):
        out = self.base / "part-review"
        summary = command("parts", self.folder, "--laps", 2, "--out", out)
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["events"], len(self.s.times(2)))
        self.assertEqual(summary["cells"], (1 + 1 + 4 + 2 + 1) * 3)
        cells = [row for row in rows(out / "cells.csv") if row["part"] == "reed"]
        self.assertEqual([row["bar"] for row in cells], ["pad", "0", "1", "2", "3", "4", "3", "4", "tail"])
        self.assertEqual(cells[3]["held_ids"], "r5")
        self.assertTrue(all(a["stop"] == b["start"] for a, b in zip(cells, cells[1:])))
        self.assertEqual(int(cells[-1]["stop"]), summary["frames"])
        ids = {(e["pass"], e["id"]) for e in rows(out / "events.csv")}
        self.assertNotIn(("2", "r0"), ids)
        self.assertNotIn(("2", "r1"), ids)

    def test_independent_rebuild(self):
        result = command("check", self.folder, "--rebuild")
        self.assertEqual(result["rebuild"]["matched_stereo_pcm"], 10)
        self.assertEqual(set(result["rebuild"]["project_inputs"]), {"song.json", "notes.csv"})
        self.assertEqual(result["mix_error"], 0)
        self.assertFalse((self.folder / "analysis").exists())

    def test_practice_pack_and_sha(self):
        archive = self.base / "練習.zip"
        result = command(
            "pack", self.folder, archive, "--layout", "practice", "--title", "窓辺", "--edition", "試奏"
        )
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(len(z.namelist()), result["files"])
            self.assertIsNone(z.testzip())
            self.assertTrue(all("analysis" not in n and "reference.flac" not in n for n in z.namelist()))
            self.assertIn("窓辺 2周版/楽譜/12-二重奏.musicxml", z.namelist())
            self.assertIn("窓辺 試奏 FLAC/01 演奏音声/07-Percussion.flac", z.namelist())
            self.assertIn('"initial": 2', z.read("窓辺 2周版/再生.html").decode())
            self.assertIn("ファイル一覧", z.read("窓辺 資料/目次.html").decode())
        with self.assertRaisesRegex(ValueError, "new zip"):
            command("pack", self.folder, archive)
        copy = self.base / "tampered"
        shutil.copytree(self.folder, copy)
        (copy / "project/bogus.wav").write_bytes(b"unlisted")
        with self.assertRaisesRegex(ValueError, "input list"):
            validate(Song(copy / "project"), copy)

    def test_ab_pages_from_clean_or_diagnostic_files(self):
        out = self.base / "ab"
        result = command(
            "audition",
            self.folder,
            self.folder,
            "--bars",
            "2-3",
            "--part",
            "all",
            "--left",
            "dry",
            "--out",
            out,
        )
        self.assertEqual(result["parts"], list(self.s.tracks))
        table = list(rows(out / "levels.csv"))
        for a, b in zip(table[::2], table[1::2]):
            level = lambda row: float(row["rms_dbfs"]) + float(row["match_db"])
            self.assertAlmostEqual(level(a), level(b), delta=0.003)
        page = (out / "part-reed.html").read_text()
        cfg = json.JSONDecoder().raw_decode(page.split("const cfg=", 1)[1])[0]
        for clip in cfg["sources"]:
            with sf.SoundFile(io.BytesIO(b64decode(clip))) as f:
                self.assertEqual((f.channels, f.frames, f.subtype), (2, result["frames"], "PCM_24"))

    def test_engraving_lap_preview_and_actual_meter(self):
        f = self.folder / "repeat/ensemble.musicxml"
        s = self.s
        film = Film(s, "ensemble", f, 2, size=(720, 1280))
        film.levels = meters(s, "ensemble", 2, film.finish, 30, clean=self.folder / "2x/audio")
        boundary = s.lead(True) + s.cycle()
        movie_index = boundary * film.fps // RATE
        self.assertEqual(round(film.presentation_time(movie_index) * RATE), boundary)
        self.assertLess(round(film.presentation_time(movie_index - 1) * RATE), boundary)
        self.assertEqual(film.next_sheet(1, 4), 3)
        self.assertIsNone(film.next_sheet(2, 4))
        self.assertEqual(film.level("reed", RATE // 2), 0)
        self.assertGreater(film.level("reed", s.lead(True) + 3600), 0)
        self.assertEqual(film.frame(9.0).size, (1920, 3413))
        self.assertEqual(film.frame(14.0).size, (1920, 3413))
        bad = self.base / "one.musicxml"
        xml(s, list(s.tracks), bad, False)
        with self.assertRaisesRegex(ValueError, "matching repeat"):
            Film(s, "ensemble", bad, 2)
        partial = Film(s, "ensemble", f, 2, seconds=11, size=(720, 1280))
        self.assertIsNone(partial.next_sheet(2, 3))
        self.assertTrue(all(p[0] < 0.23 for p in partial.hit_list(len(partial.grid) - 3)))
        self.assertEqual(partial.hit_list(len(partial.grid) - 2), [])
