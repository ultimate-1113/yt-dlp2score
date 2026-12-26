"""Independent clock, discrepancy, part attribution and approved-mix regressions."""

from base64 import b64decode
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from parts import transfer
from scoreflow import parser, run
from song import RATE, load, rows, save, sha, table
from spectrum import measure


def command(*args):
    return run(parser().parse_args([str(v) for v in args]))


class Audit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name).resolve()
        self.assets = self.p / "analysis"
        self.assets.mkdir()
        self.master = self.p / "master.txt"
        self.master.write_text("approved")
        self.data = np.zeros((12000, 2), dtype="i")
        self.data[0:6000] = [200000, 170000]
        self.data[9000:] = 2000  # tail without another event
        self.zero = np.zeros_like(self.data)

    def take(self, name, a, b, mix=None, group=None):
        root = self.p / name
        root.mkdir()
        assets = {"a": a, "b": b, "mix": a + b if mix is None else mix, "pair": a + b if group is None else group}
        for k, x in assets.items():
            sf.write(root / (k + ".flac"), x << 8, RATE, subtype="PCM_24")
        m = dict(
            mix="mix.flac", parts={"a": "a.flac", "b": "b.flac"},
            groups=dict(pair=dict(parts=["a", "b"], file="pair.flac")),
            fixed=dict(master=str(self.master)),
            spans=[[1, 1, "A", 0, 3000], [1, 2, "B", 3000, 6000], [2, 2, "B", 6000, 9000],
                   [2, "tail", "", 9000, 12000]],
            events=[
                ["a1", "a", 1, 48, 100, 3200, 4200], ["a2", "a", 2, 60, 3000, 3400, 3400],
                ["b1", "b", 1, 60, 3000, 3400, 3400], ["a3", "a", 2, 62, 3400, 3600, 3600],
                ["a4", "a", 2, 60, 3750, 4500, 4800], ["b1", "b", 1, 60, 6000, 6400, 6400],
            ],
        )
        save(root / "take.json", m)
        return root / "take.json"

    def test_spans_carry_pedal_unison_motion_and_tail(self):
        src = self.take("in", self.data, self.zero)
        out = self.p / "out"
        report = command("parts", src, "--out", out)
        self.assertEqual((report["cells"], report["events"], report["bars"]), (8, 6, 3))
        self.assertIsNone(report["mix_different_values"])
        cells = list(rows(out / "cells.csv"))
        self.assertEqual(cells[2]["held_ids"], "a1")
        self.assertEqual(cells[-2]["nonzero_frames"], "3000")
        self.assertEqual(cells[-2]["events"], "0")
        self.assertEqual(cells[-1]["nonzero_frames"], "0")
        ev = {r["id"]: r for r in rows(out / "events.csv")}
        self.assertEqual(ev["a2"]["same_midi_other_parts"], "b1")
        self.assertEqual(ev["a2"]["possible_lower_partials"], "a1*2")
        self.assertEqual(ev["a3"]["pedal_ids"], "a1")
        self.assertFalse(ev["a3"]["held_ids"])  # ending at the new attack is not overlap
        self.assertEqual([ev[k]["lane_step"] for k in ("a3", "a4")], ["2", "-2"])
        with self.assertRaisesRegex(ValueError, "new folder"):
            command("parts", src, "--out", out)

    def test_three_way_redistribution_rounding_and_headroom(self):
        parts = dict(a=self.data, b=-self.data, c=self.zero)
        x = np.full(self.data.shape, 1.6 / 8388608.0)
        revised = transfer(parts, [("a", "c", x), ("b", "c", x)])
        np.testing.assert_array_equal(revised["c"], 4)
        np.testing.assert_array_equal(sum(revised.values()), sum(parts.values()))
        self.assertFalse(parts["c"].any())
        with self.assertRaisesRegex(ValueError, "clip"):
            transfer(parts, [("a", "c", np.ones_like(x))])
        with self.assertRaisesRegex(ValueError, "transfer"):
            transfer(parts, [("a", "c", x[:, 0])])

    def test_edit_bounds_on_both_sides_and_fixed_masters(self):
        src = self.take("before", self.data, self.zero)
        delta = self.zero.copy()
        delta[3000:3200, 1] = 1
        dst = self.take("new", self.data - delta, delta)
        allowed = self.p / "allowed.csv"
        for label, a, b, channel in [("left", 3000, 3200, "L"), ("outside", 3000, 3199, "R"),
                                      ("ok", 3000, 3200, "R")]:
            table(allowed, ["part", "start", "stop", "channel"], [[k, a, b, channel] for k in ("a", "b")])
            args = ("parts", dst, "--against", src, "--allow", allowed, "--out", self.p / label)
            if label == "ok":
                report = command(*args)
                self.assertEqual(report["changed_parts"], ["a", "b"])
                self.assertEqual(report["changed_cells"], 2)
                self.assertEqual(report["mix_different_values"], 0)
            else:
                with self.assertRaisesRegex(ValueError, "outside allowed"):
                    command(*args)
                summary = load(self.p / label / "summary.json")
                self.assertFalse(summary["passed"])
                errors = list(rows(self.p / label / "issues.csv"))
                self.assertEqual([r["target"] for r in errors], ["a", "b"])
                self.assertEqual({r["channel"] for r in errors}, {"R"})
        m = load(dst)
        (dst.parent / "master.txt").write_text("changed")
        m["fixed"]["master"] = "master.txt"
        save(dst, m)
        with self.assertRaisesRegex(ValueError, "fixed files"):
            command("parts", dst, "--against", src, "--out", self.p / "unsafe")

    def test_one_value_in_a_sum_or_subgroup_cannot_pass(self):
        src = self.take("before", self.data, self.zero)
        altered = self.data.copy()
        altered[11999, 0] -= 1
        for kind in ("mix", "group"):
            dst = self.take(kind, self.data, self.zero, **{kind: altered})
            with self.assertRaisesRegex(ValueError, "sum mismatch.*11999"):
                command("parts", dst, "--against", src, "--out", self.p / (kind + "-issues"))
        dst = self.take("different", altered, self.zero)
        with self.assertRaisesRegex(ValueError, "approved mix mismatch"):
            command("parts", dst, "--against", src, "--out", self.p / "bad")

    def test_clock_holes_and_duplicate_onsets(self):
        src = self.take("before", self.data, self.zero)
        m = load(src)
        m["spans"][1][3] += 1
        save(src, m)
        with self.assertRaisesRegex(ValueError, "every frame"):
            command("parts", src, "--out", self.p / "bad")
        m["spans"][1][3] -= 1
        m["events"].append(m["events"][0])
        save(src, m)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            command("parts", src, "--out", self.p / "bad")

    def make_recording(self):
        # Two test signals in regions with no written events. One cancels in mono.
        save(self.p / "song.json", dict(title="QA", bpm=120, meters=["4/4", "4/4"], repeat_from=2,
                                       tracks=[dict(id="x", name="test", kind="synth")]))
        t = np.arange(6 * RATE) / RATE
        one = (t > .3) * (t < .8) * np.sin(2 * np.pi * 375 * t) * .1
        two = (t > 4.3) * (t < 4.8) * np.sin(2 * np.pi * 1125 * t) * .1
        ref = self.assets / "reference48.flac"
        sf.write(ref, np.column_stack((one, one)), RATE, subtype="PCM_24")
        x = np.rint(np.column_stack((two, -two)) * 8388608).astype("int32")
        path = self.take("rendered", x, x * 0)
        d = load(path)
        d.update(spans=[[1, 1, "A", 0, 2 * RATE], [1, 2, "B", 2 * RATE, 4 * RATE],
                        [2, 2, "B", 4 * RATE, 6 * RATE]], events=[])
        save(path, d)
        return ref, path.parent / "mix.flac", path

    def test_score_independent_deficit_side_only_excess_and_mass(self):
        _, mix, _ = self.make_recording()
        measure(self.p, mix, detail=True, laps=2, window=4096, tag="both")
        folder = self.assets / "both"
        result = load(folder / "summary.json")
        for area in result["areas"].values():
            self.assertAlmostEqual(area["overlap_denominator"] - area["overlap_numerator"],
                                   area["missing_amplitude"] + area["excess_amplitude"], places=6)
        cues = list(rows(folder / "runs.csv"))
        for kind, lap, hz in (("missing", "1", 375), ("excess", "2", 1125)):
            peak = max((r for r in cues if r["direction"] == kind), key=lambda r: float(r["sum_abs_diff"]))
            self.assertEqual(peak["pass"], lap)
            self.assertAlmostEqual(float(peak["max_diff_hz"]), hz)
            self.assertGreater(int(peak["windows"]), 10)
        selected = {(r["pass"], r["bar"], r["direction"]): r for r in rows(folder / "cues.csv")}
        self.assertEqual(len(selected), 6)
        self.assertTrue(float(selected["1", "1", "missing"]["rms_delta_db"]) < -90)
        self.assertEqual(float(selected["2", "2", "excess"]["hz"]), 1125)
        self.assertEqual(selected["1", "2", "missing"]["peak_source_s"], "")
        windows = list(rows(folder / "windows.csv"))
        self.assertTrue(any(r["pass"] == "2" and float(r["mix_mono_fold_db"]) < -100
                            and float(r["mix_side_dbfs"]) > -30 for r in windows))
        self.assertTrue(any(r["bar"] == "2" and r["pass"] == "1" for r in windows))
        with self.assertRaisesRegex(ValueError, "fresh"):
            measure(self.p, mix, tag="both")

    def test_mismatched_padding_and_48k_review_without_cache(self):
        from analysis import excerpt
        ref, _, _ = self.make_recording()
        padded = self.p / "delayed.flac"
        sf.write(padded, np.pad(sf.read(ref)[0], ((4000, 0), (0, 0))), RATE, subtype="PCM_24")
        stats = measure(self.p, padded, mix_downbeat_s=4000 / RATE, laps=2)
        self.assertEqual(stats["all"]["overlap_pct"], 100)
        self.assertEqual(command("review", self.p)["passes_reviewed"], 1)
        np.testing.assert_allclose(excerpt(self.p, .4, .5), excerpt(self.p)[9600:21600], atol=1e-7)
        self.assertFalse((self.assets / "reference.flac").exists())
        self.assertEqual(len(excerpt(self.p, -.1, .3)), 7200)
        with self.assertRaisesRegex(ValueError, "short"):
            measure(self.p, padded, mix_downbeat_s=.25, laps=2)

    def test_private_clip_roundtrip_and_reference_binding(self):
        ref, mix, take = self.make_recording()
        measure(self.p, mix, gain_db=2.5, laps=2)
        report = self.assets / "spectrum/summary.json"

        def listen(lap, bars, name):
            return command("compare-source", take, "--report", report, "--part", "a,pair",
                           "--lap", lap, "--bars", bars, "--name", name, "--margin-ms", "0")

        for lap in [1, 2]:
            result = listen(lap, str(lap), "page" + str(lap))
            file = Path(result["output"])
            self.assertTrue(file.is_relative_to(self.assets))
            cfg = json.JSONDecoder().raw_decode(file.read_text().split("const cfg=")[1])[0]
            i = 0 if lap == 1 else 4 * RATE
            self.assertEqual([i, i, 2 * RATE], [cfg["mix_start"], cfg["source_start"], cfg["frames"]])
            self.assertEqual(len(cfg["clips"]), 4)
            for j, f in enumerate((ref, mix, take.parent / "a.flac", take.parent / "pair.flac")):
                y, sr = sf.read(io.BytesIO(b64decode(cfg["clips"][j])))
                self.assertEqual(sr, RATE)
                scale = cfg["common_pad"] * (10 ** (2.5 / 20) if j else 1)
                x = sf.read(f, start=i, frames=2 * RATE)[0] * scale
                self.assertLess(np.max(np.abs(y - x)), 1 / 8388608)
        self.assertEqual(list(take.parent.glob("*.html")), [])
        with self.assertRaisesRegex(ValueError, "outside this pass"):
            listen(2, "1", "missing")
        with self.assertRaisesRegex(ValueError, "new"):
            listen(1, "1", "page1")
        with self.assertRaisesRegex(ValueError, "short listening"):
            listen(1, "1", "../escape")
        digest = sha(ref)
        sf.write(ref, np.zeros((6 * RATE, 2)), RATE, subtype="PCM_24")
        self.assertNotEqual(sha(ref), digest)
        with self.assertRaisesRegex(ValueError, "recording changed"):
            listen(1, "1", "other")
        self.assertFalse((report.parent / "other.html").exists())
