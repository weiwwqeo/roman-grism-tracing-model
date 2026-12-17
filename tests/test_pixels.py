"""Pixel API checks using the shipped G01 and G28 sources."""

import unittest
from pathlib import Path

import numpy as np

from roman_trace import Detector, Registration, TraceModel, get_trace, pixel_to_fpa

ROOT = Path(__file__).resolve().parents[1]


class PixelTests(unittest.TestCase):
    def setUp(self):
        self.reg = Registration.read(ROOT / "examples/G28.json")
        self.model = TraceModel(self.reg)
        self.x, self.y = 3984.1632759633258, 2862.951656439302

    def test_default_rows(self):
        x, y = self.x, self.y
        dx, dy, w = get_trace(x, y, detector="WFI07", registration=self.reg)
        np.testing.assert_array_equal(y + dy, np.arange(2295, 3000))
        self.assertTrue(np.all(np.diff(w) > 0))
        self.assertTrue(1.065 <= w.min() < w.max() <= 1.835)
        xx, yy = self.model.predict(*pixel_to_fpa(x, y, 7), 7, w, direct_xy=(x, y))
        np.testing.assert_allclose([dx + x, dy + y], [xx[0], yy[0]], atol=1e-7, rtol=0)
        # Omitting registration explicitly selects nominal geometry.
        nominal = TraceModel(Registration(0, 0, 0))
        np.testing.assert_allclose(get_trace(x, y, 7), nominal.get_trace(x, y, 7))

    def test_rows_and_batch(self):
        x, y = [50, self.x], self.y
        batch = self.model.get_trace(x, y, 7)
        self.assertTrue(np.isnan(batch[2]).any())
        for i, xi in enumerate(x):
            single = self.model.get_trace(xi, y, 7)
            for a, b in zip(batch, single):
                np.testing.assert_allclose(a[i, : len(b)], b, atol=1e-7, rtol=0)
                self.assertTrue(np.isnan(a[i, len(b) :]).all())
        rows = np.array([[2400, 2401], [2600, -5000]])
        dx, dy, w = self.model.get_trace(x, y, 7, rows=rows)
        self.assertTrue(np.isnan([dx[1, 1], dy[1, 1], w[1, 1]]).all())
        np.testing.assert_allclose((dy + y)[np.isfinite(w)], [2400, 2401, 2600])

    def test_g01_all_detectors(self):
        cat = np.genfromtxt(
            ROOT / "notebooks/data/G01_geometry.csv", delimiter=",", names=True
        )
        model = TraceModel(Registration.read(ROOT / "examples/G01.json"))
        wave = [1.065, 1.45, 1.835]
        for n in range(1, 19):
            g = cat[cat["sca"] == n]
            x, y = g["x0"], g["y0"]
            dx, dy, w = model.get_trace(x, y, n, wavelength=wave)
            xx, yy = model.predict(g["u_deg"], g["v_deg"], n, wave, direct_xy=(x, y))
            np.testing.assert_allclose(dx + x[:, None], xx, atol=0.002, rtol=0)
            np.testing.assert_allclose(dy + y[:, None], yy, atol=0.002, rtol=0)
            np.testing.assert_array_equal(w, np.tile(wave, (len(x), 1)))

    def test_l2_uses_field_once(self):
        class ExampleDetector(Detector):
            sca = 1

            def field(self, x, y):
                return -0.027908493268371477, 0.10433509469293888

        det = ExampleDetector.__new__(ExampleDetector)
        model = TraceModel(Registration.read(ROOT / "examples/G01.json"))
        x, y = 738.8986293361404, 4332.705999183328
        dx, dy, w = det.get_trace(model, x, y, wavelength=[1.065, 1.285])
        np.testing.assert_allclose(dx + x, [741.59953490, 741.11812860], atol=1e-7, rtol=0)
        np.testing.assert_allclose(
            dy + y, [3811.34711362, 4010.70316473], atol=1e-7, rtol=0
        )
        np.testing.assert_array_equal(w, [1.065, 1.285])
        dx, dy, w = model.get_trace(x, y, 1)
        self.assertTrue(np.any(y + dy < 4088) and np.any(y + dy >= 4088))

    def test_invalid(self):
        for kw in ({"rows": [1], "wavelength": [1.2]}, {"wavelength": [12000]}):
            with self.assertRaises(ValueError):
                get_trace(self.x, self.y, 7, **kw)
        for n in ["WFI00", 19, 2.5]:
            with self.assertRaises(ValueError):
                get_trace(self.x, self.y, n)
