import unittest, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from effects import SR, taps, decays, pulsation, comb_track, summarize_window, metric, sweep_fit, sustained
from scipy import signal as ss
import numpy as np


class FxChecks(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(SR * 3) / SR
        self.y = np.random.default_rng(24).standard_normal(SR * 3) * 0.08
        self.x = np.column_stack([self.y, self.y])

    def test_separate_level_from_tone(self):
        def kinds(x):
            a = np.array(list(map(metric, np.array_split(x, 24))))
            return {r["kind"] for r in summarize_window(a)}

        self.assertEqual(kinds(self.x * 10 ** (-self.t[:, None] * 4 / 20)), {"fade"})
        filt = ss.sosfilt(ss.butter(4, 1000, fs=SR, output="sos"), self.x, axis=0)
        z = (self.x * (3 - self.t[:, None]) + filt * self.t[:, None]) / 3
        y = z.copy()
        for frame in np.split(y, 24):
            frame *= 0.1 / np.std(frame)
        self.assertEqual(kinds(y), {"darken"})
        self.assertEqual(kinds(y[::-1]), {"brighten"})

    def test_motion_comparison(self):
        q = np.linspace(0, 1, 32)

        def ramp(v):
            a = np.zeros((len(q), 14))
            a[:, 0] = -21
            a[:, 7] = -14 + q * v
            return a

        u = ramp(10)
        for d, status in [(10, "similar"), (0, "weaker"), (-8, "opposite"), (23, "stronger")]:
            y = ramp(d)
            y[:, 0] += 7
            r = sweep_fit(u, y, "brighten")
            self.assertEqual(r["status"], status)
            self.assertAlmostEqual(r["perf_db"], d)
        y[:, 0] = -120
        self.assertEqual(sweep_fit(u, y, "brighten")["status"], "uncertain")

    def test_sustained(self):
        def row(hf, level=-12, active=1, side=-8):
            return dict(
                active=active, power_db=level, metrics=dict(air_ratio_db=hf, side_mid_db=side, pan_db=0)
            )

        x = {"bars": [row(-10)] * 9}
        y = {"bars": [row(-10 + delta, -17) for delta in (0, -2.5, -2.9, -2.7, 2.1, -2, 2.2, 2.5, 0)]}
        a = sustained(x, y, 5)
        self.assertEqual([(r["bar"], r["last_bar"], r["largest_bar"]) for r in a], [(2, 4, 3), (7, 8, 8)])
        self.assertAlmostEqual(a[0]["mean_db"], -2.7)
        y["bars"][2] = row(-11, -100, 0)
        self.assertEqual(len(sustained(x, y, 5)), 1)
        self.assertFalse(sustained(x, {"bars": [row(-10, -17, 1, -91)] * 9}, 5))
        self.assertTrue(sustained(x, {"bars": [row(-10, -17, 1, -13)] * 9}, 5))

    def test_echo(self):
        delay = round(0.237 * SR)
        wet = np.r_[np.zeros(delay), self.y[:-delay]] * 0.6
        result = taps(np.column_stack([self.y, wet]), 96)
        self.assertEqual(result[0]["path"], "LR")
        self.assertAlmostEqual(result[0]["ms"], 237.0, places=3)
        self.assertFalse(taps(np.random.default_rng(2).normal(size=self.x.shape) * 0.05, 96))
        self.assertFalse(taps(np.zeros_like(self.x), 96))

    def test_decay(self):
        target = 1.2
        z = np.exp((-6.907755 / target) * self.t[:, None]) * self.x
        e = decays(z)
        self.assertTrue(e)
        self.assertLess(abs(e[0]["t60_proxy_s"] - target), 0.06)
        self.assertFalse(decays(np.zeros_like(z)))

    def test_pulse(self):
        z = self.x * 10 ** (np.sin(2 * np.pi * 4.25 * self.t[:, None]) * 4 / 20)
        self.assertAlmostEqual(pulsation(z, 96)["hz"], 4.25, delta=0.06)

    def test_comb(self):
        w = self.y + 0.77 * np.interp(self.t - 0.002 - 0.001 * np.sin(np.pi * self.t), self.t, self.y)
        result = comb_track(np.column_stack([w, w]))
        self.assertTrue(0.7 < result["low_ms"] < 1.4 and 2.6 < result["high_ms"] < 3.3)


if __name__ == "__main__":
    unittest.main()
