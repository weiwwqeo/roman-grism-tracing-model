import tempfile
import unittest
from pathlib import Path

import numpy as np

from roman_trace import Registration, TraceModel, sky_to_fpa
from roman_trace.geometry import correction, design
from roman_trace.model import projection


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.reg = Registration(
            -9.909532742633385, -14.662631856684458, -1.2871931142841626e-05
        )
        self.mod = TraceModel(self.reg)
        self.u, self.v = -0.027908493268371477, 0.10433509469293888
        self.xy = (738.8986293361404, 4332.705999183328)

    def test_known_source(self):
        x, y = self.mod.predict(self.u, self.v, 1, [1.065, 1.285], direct_xy=self.xy)
        np.testing.assert_allclose(x, [[741.59953490, 741.11812860]], atol=1e-7, rtol=0)
        np.testing.assert_allclose(y, [[3811.34711362, 4010.70316473]], atol=1e-7, rtol=0)
        b = self.mod.get_beam_trace(self.u, self.v, 1, wavelength=[1.065, 1.285])[0]
        np.testing.assert_allclose(b["trace_sca_x"], x, atol=1e-5, rtol=0)
        a, _ = self.mod.at_rows(self.u, self.v, 1, 3811, baseline=True)
        self.assertAlmostEqual(a[0, 0], 741.5677644087966, places=7)

    def test_batch_and_inverse(self):
        m = self.mod
        x, y = m.predict([self.u, self.u + 0.0001], self.v, 1)
        self.assertEqual(x.shape, (2, 15))
        u, w = m.at_rows([self.u, self.u + 0.0001], self.v, 1, y)
        np.testing.assert_allclose(u, x, rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            w, np.tile(np.linspace(1.065, 1.835, 15), (2, 1)), rtol=0, atol=1e-8
        )
        self.assertTrue(np.isnan(m.at_rows(self.u, self.v, 1, -5000)[0]).all())

    def test_basis(self):
        x = np.array([200, 2000, 3970])
        y = np.array([2044, 33, 950])
        b = np.arange(45) / 100
        np.testing.assert_allclose(
            design(x, y, y + 30) @ b, correction(b, x, y, y[:, None] + 30)[:, 0]
        )

    def test_registration(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.json"
            self.reg.write(p)
            self.assertEqual(self.reg, Registration.read(p))
        np.testing.assert_allclose(Registration(2, 4, np.pi / 2).apply(1, 0), [2, 5])
        np.testing.assert_allclose(sky_to_fpa(20, 40, 20, 40, 75, 1.0), [0, 0], atol=1e-11)

    def test_reject_unsupported(self):
        for arg in [{"order": "0"}, {"width": 2}, {"wavelength": [13000]}]:
            with self.assertRaises(ValueError):
                self.mod.get_beam_trace(0, 0, 1, **arg)
        with self.assertRaises(ValueError):
            self.mod.predict(0, 0, 19)
        with self.assertRaises(ValueError):
            Registration(0, np.nan, 0)

    def test_blue_solver(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("Requires l2 extra")
        from roman_trace.registration import EDGES, fit_edges

        records = []
        for n in (1, 2, 3, 7, 10, 15, 17):
            from roman_trace.model import configuration

            a, b = configuration()["detector_model"]["xy_centers"][n]
            u, v = np.array([a * 100]), np.array([b * 100])
            x, y = projection(n, *self.reg.apply(u, v), [EDGES[n]])
            records.append([n, u[0], v[0], x[0, 0], y[0, 0]])
        stars = pd.DataFrame(records, columns=["sca", "fx", "fy", "xm", "ym"])
        ans = fit_edges(stars)
        self.assertAlmostEqual(ans.dx_fpa, self.reg.dx_fpa, places=5)
        self.assertAlmostEqual(ans.dy_fpa, self.reg.dy_fpa, places=5)
        self.assertAlmostEqual(ans.theta_rad, self.reg.theta_rad, places=9)
        with self.assertRaises(ValueError):
            fit_edges(stars.head(2))
