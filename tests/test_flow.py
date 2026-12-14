"""No network, no reference song, no external bank, no model. Run with unittest discover -s tests."""

import soundfile as sf
import numpy as np

import sys, tempfile, shutil, unittest
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME / "scripts"))
import scoreflow
from song import Song, Q
from mix import sequences, ticks, wet_taps, smooth_gate
from movie import ring_positions
from verify import inspect_xml, inspect_midi, validate
from notation import xml, midi


class GridTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = Path(d.name) / "song"
        shutil.copytree(HOME / "examples/mini", self.p)
        self.s = Song(self.p)

    def test_score(self):
        s = self.s
        self.assertEqual(s.n, 4)
        self.assertEqual(len(s.notes), 40)
        self.assertEqual(s.bars[3].meter, "5/4")
        self.assertAlmostEqual(s.duration, 8 * 60 / 112 + 4)
        self.assertEqual(s.byid["r2"].a, Q(1, 3))
        self.assertEqual(s.byid["r5"].b, Q(9, 2))
        self.assertEqual(s.byid["k1"].hold, Q(4))
        self.assertEqual(s.lead(True), 102857)
        self.assertEqual(len(s.times(2)), 79)
        self.assertEqual([b for n, b, a, c in sequences(s, 2)], [0, 1, 2, 3, 4, 1, 2, 3, 4, -1])

    def test_repeats(self):
        s = self.s
        dest = self.p / "x.xml"
        xml(s, list(s.tracks), dest, True)
        self.assertEqual(inspect_xml(s, dest, list(s.tracks), True), 40)
        self.assertIn("tuplet", dest.read_text())
        self.assertIn('type="stop"', dest.read_text())
        midi(s, list(s.tracks), self.p / "x.mid", 2)
        inspect_midi(s, self.p / "x.mid", 2)
        altered = dest.read_text().replace("<step>G</step>", "<step>A</step>", 1)
        dest.write_text(altered)
        with self.assertRaises(ValueError):
            inspect_xml(s, dest, list(s.tracks), True)

    def test_ring_gap(self):
        self.assertEqual(ring_positions(4, 3, 5, 0.25), (0.0625, 1 - 0.25 / 3, -0.0625))
        self.assertEqual(ring_positions(4, 3, 5, 0.5), (0.125, 1.0, 0.0))
        self.assertEqual(ring_positions(5, 4, None, 4.75), (0.95, 1.0, -1.0))
        for prev, cur, nxt in [(3, 4, 4), (4, 5, 6), (6, 7, 6), (7, 3, 4)]:
            for j in np.arange(0.5, cur, 0.005):
                a, b, c = ring_positions(cur, prev, nxt, j)
                self.assertAlmostEqual((a - c) * cur, 0.5)

    def test_clicks(self):
        self.assertEqual(len(list(ticks(self.s, "ensemble", 2))), 3)
        for a, strong, n in ticks(self.s, "reed", 2):
            for lap, i, t, b, end in self.s.times(2, True):
                if self.s.byid[i].track == "reed":
                    self.assertFalse(t < a + n and a < end)

    def test_reject(self):
        f = self.p / "notes.csv"
        original = f.read_text()
        for mod in [
            original.replace("r8,", "r6,"),
            original.replace("r3,reed,1,1,2/3", "r3,reed,1,1,1/6"),
            original.replace("r4,reed,1,1,1,2", "r4,reed,1,1,1,1/7"),
        ]:
            f.write_text(mod)
            with self.assertRaises(ValueError):
                Song(self.p)

    def test_windowed_return(self):
        s = self.s
        on = s.lead(False) + s.sample(s.place(2, 0))
        off = s.lead(False) + s.sample(s.place(2, 1))
        x = np.zeros(off + 6000)
        x[on - 4800] = 0.8
        x[off - 4800] = 0.7
        y = np.zeros((len(x), 2))
        s.tracks["reed"]["echo_taps"] = [dict(seconds=0.2, db=-7, pan=-1, **{"from": [2, 0], "to": [2, 1]})]
        wet_taps(s, "reed", x, y)
        self.assertEqual(float(np.max(np.abs(y[:on]))), 0)
        self.assertGreater(float(np.max(np.abs(y[on + 4800 : on + 4900, 0]))), 0.01)
        self.assertEqual(float(np.max(np.abs(y[off:]))), 0)
        self.assertEqual(float(np.max(np.abs(y[:, 1]))), 0)
        smooth_gate(y, [(on, on + 3800), (on + 5800, off)])
        self.assertEqual(float(np.max(np.abs(y[on + 3800 : on + 5800]))), 0)

    def test_reject_reference_bank(self):
        location = self.p / "analysis" / "temporary"
        location.mkdir(parents=True)
        opts = scoreflow.parser().parse_args(["build", str(self.p), "--bank", str(location)])
        with self.assertRaisesRegex(ValueError, "outside analysis"):
            scoreflow.run(opts)

    def test_no_source(self):
        opts = scoreflow.parser().parse_args(["build", str(self.p), "--video", "none", "--laps", "1,2"])
        (self.p / "analysis").mkdir()
        (self.p / "analysis/reference.flac").write_bytes(b"not audio")
        files = []

        def audit(ev, params):
            if ev == "open" and params:
                files.append(str(params[0]))

        sys.addaudithook(audit)
        result = scoreflow.run(opts)
        self.assertTrue(result["verified"])
        self.assertFalse(any("analysis/reference" in f for f in files))
        folder = self.p / "release"
        self.assertFalse((folder / "analysis").exists())
        self.assertTrue((folder / "1x/audio/ensemble.flac").is_file())
        report = validate(Song(folder / "project"), folder)
        self.assertGreater(report["audio"]["reed"]["zero_rest_frames"], 10000)
        self.assertLess(report["mix_error"], 0.000002)
        banned = {".onnx", ".pt", ".webm", ".sf2"}
        self.assertFalse(any(p.suffix in banned for p in folder.rglob("*")))
        name = folder / "master/reed.flac"
        z, fs = sf.read(name, always_2d=True)
        z[-25:] = 0.1
        sf.write(name, z, fs, subtype="PCM_24")
        with self.assertRaisesRegex(ValueError, "unexpected signal"):
            validate(self.s, folder)


if __name__ == "__main__":
    unittest.main()
