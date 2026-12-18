"""Point-source wavelength solution, including the edge and inverse conventions."""

import unittest
from pathlib import Path

import numpy as np

from roman_trace import Grism, TraceModel, pixel_to_fpa, wavelength_offset_nm

ROOT = Path(__file__).resolve().parents[1]


class CalibratedTests(unittest.TestCase):
    def test_reference_and_units(self):
        m = Grism.exposure("G28")
        x, y = 3984.1632759633258, 2862.951656439302
        dx, dy, w = m.get_trace(x, y, "WFI07", rows=[2300, 2600, 2900])
        np.testing.assert_allclose(
            dx, [-202.697719112333, -212.382424310719, -221.754270851854], atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(dy + y, [2300, 2600, 2900])
        np.testing.assert_allclose(
            w, [1.072476984432, 1.399865201783, 1.728049666553], atol=1e-10, rtol=0
        )
        self.assertAlmostEqual(wavelength_offset_nm(7, x, y), 0.986053437604)
        self.assertAlmostEqual(wavelength_offset_nm(18, 2044, 2044), 0.133670009265)
        for exp in ("G01", "G06", "G16", "G31", "G41", "G99"):
            with self.assertRaises(ValueError):
                Grism.exposure(exp)

    def test_all_scas(self):
        m = Grism.exposure("G02")
        raw = TraceModel(m.registration, coefficients=m.beta)
        wave = np.array([1.10, 1.40, 1.75])
        x = np.array([800.0, 3200.0, 2044.0])
        y = np.array([1700.0, 2800.0, 4210.0])
        for n in range(1, 19):
            dx, dy, w = m.get_trace(x, y, n, wavelength=wave)
            shift = wavelength_offset_nm(n, x, y)
            self.assertAlmostEqual(shift[-1], 1.05)
            for j in range(len(x)):
                expected = raw.get_trace(x[j], y[j], n, wavelength=wave - shift[j] / 1000)
                np.testing.assert_allclose([dx[j], dy[j]], expected[:2], atol=1e-7, rtol=0)
            out = m.get_trace(x, y, n, rows=dy + y[:, None])
            np.testing.assert_allclose(out[0], dx, atol=1e-6, rtol=0)
            np.testing.assert_allclose(out[2], w, atol=1e-8, rtol=0)
            sky = pixel_to_fpa(x, y, n)
            beam = m.get_beam_trace(*sky, n, wavelength=wave, direct_xy=(x, y))
            np.testing.assert_allclose(beam[0]["trace_sca_y"][0], dy[0] + y[0])
            np.testing.assert_array_equal(beam[0]["trace_wvl"][0], wave)
            np.testing.assert_allclose(
                m.predict(*sky, n, baseline=True), raw.predict(*sky, n, baseline=True)
            )

    def test_limits_and_morphology(self):
        m = Grism.exposure("G28")
        with self.assertRaises(ValueError):
            m.get_trace(2044, 2044, 18, wavelength=[1.01])
        wide = Grism(m.registration, extended=True)
        self.assertTrue(
            np.isfinite(wide.get_trace(2044, 2044, 18, wavelength=[1.01])).all()
        )
        self.assertTrue(np.isnan(m.get_trace(2044, 2044, 18, rows=[-4000])[2]).all())
        for n in [0, 19]:
            with self.assertRaises(ValueError):
                wavelength_offset_nm(n, 2044, 2044)
        with self.assertRaises(ValueError):
            wavelength_offset_nm(18, np.nan, 1)
        x, y = 2044.0, 4087.25
        sky = pixel_to_fpa(x, y, 18)
        ref = m.predict(*sky, 18, [1.35], direct_xy=(x, y), wavelength_xy=(x, 4087))
        raw = TraceModel(m.registration, coefficients=m.beta)
        expected = raw.predict(
            *sky, 18, [1.35 - wavelength_offset_nm(18, x, 4087) / 1000], direct_xy=(x, y)
        )
        np.testing.assert_allclose(ref, expected)

    def test_registration(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("Requires demo or l2 extra")
        from roman_trace.registration import fit_edges

        e = pd.read_csv(ROOT / "notebooks/data/blue_edges.csv")
        saved = e.copy()
        fit = fit_edges(e, calibrated=True)
        reg = Grism.exposure("G28").registration
        np.testing.assert_allclose(
            [fit.dx_fpa, fit.dy_fpa], [reg.dx_fpa, reg.dy_fpa], atol=2e-5, rtol=0
        )
        self.assertAlmostEqual(fit.theta_rad, reg.theta_rad, places=9)
        pd.testing.assert_frame_equal(e, saved)
