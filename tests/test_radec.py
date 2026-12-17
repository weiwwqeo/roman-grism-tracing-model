"""Exercise sky projection and clipping without requiring an L2 installation."""

import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from roman_trace import Detector, Registration, TraceModel

ROOT = Path(__file__).resolve().parents[1]


class SkyTests(unittest.TestCase):
    def setUp(self):
        self.model = TraceModel(Registration.read(ROOT / "examples/G01.json"))
        # G01 WFI01, source #71360 and two control positions on the same SCA.
        self.ra = np.array([264.37611504801134, 264.4919961316572, 264.512538080207])
        self.dec = np.array([73.02292057904975, 73.09563601461772, 73.00827613112443])
        self.x = np.array([738.7939806509992, 2000.0, 2000.0])
        self.y = np.array([4332.647556668618, 2000.0, 4900.0])
        self.wcs = Mock()
        self.det = Detector(
            {
                "meta": {
                    "instrument": {"detector": "WFI01", "optical_element": "GRISM"},
                    "pointing": {
                        "target_aperture": "WFI_CEN",
                        "target_ra": 264.254990266144,
                        "target_dec": 73.12500324383895,
                        "pa_aperture": 175.85889172376127,
                    },
                    "velocity_aberration": {"scale_factor": 1.000011868862628},
                    "exposure": {"start_time": "G01"},
                    "wcs": self.wcs,
                }
            }
        )

    def trace(self, idx, **kwargs):
        self.wcs.invert.return_value = self.x[idx], self.y[idx]
        self.wcs.return_value = self.ra[idx], self.dec[idx]
        return self.det.get_trace_radec(self.model, self.ra[idx], self.dec[idx], **kwargs)

    def test_off_chip_origin(self):
        dx, dy, w = self.trace(0)
        self.assertFalse(self.wcs.invert.call_args.kwargs["with_bounding_box"])
        self.assertFalse(self.wcs.call_args.kwargs["with_bounding_box"])
        np.testing.assert_array_equal(
            self.wcs.invert.call_args.args, [[self.ra[0]], [self.dec[0]]]
        )
        np.testing.assert_array_equal(self.y[0] + dy, np.arange(3812, 4088))
        self.assertTrue(np.all(np.diff(w) > 0))
        x, y, wave = self.trace(0, absolute=True)
        np.testing.assert_allclose((x, y, wave), (dx + self.x[0], dy + self.y[0], w))
        full = self.trace(0, on_detector=False)
        self.assertGreater(len(full[2]), len(w))
        np.testing.assert_allclose(
            full, self.det.get_trace(self.model, self.x[0], self.y[0])
        )

    def test_batch_preserves_sources(self):
        batch = self.trace(slice(None))
        for i in range(3):
            for actual, ref in zip(batch, self.trace(i)):
                np.testing.assert_allclose(actual[i, : len(ref)], ref, atol=1e-9)
                self.assertTrue(np.isnan(actual[i, len(ref) :]).all())
        self.assertTrue(np.isnan(batch[2][2]).all())
        for a in self.trace(2):
            self.assertEqual(a.shape, (0,))
        for a in self.trace([2]):
            self.assertEqual(a.shape, (1, 0))

    def test_explicit_sampling(self):
        grid = [1.25, 1.8, 1.1]
        _, _, w = self.trace(0, wavelength=grid)
        np.testing.assert_array_equal(w, [1.25, 1.1])
        _, _, full = self.trace(0, wavelength=grid, on_detector=False)
        np.testing.assert_array_equal(full, grid)
        _, y, _ = self.trace(0, absolute=True, rows=[4088, 4087, 3812, 5000])
        np.testing.assert_array_equal(y, [4087, 3812])
        with self.assertRaises(ValueError):
            self.trace(0, rows=[3800], wavelength=grid)
        with self.assertRaises(ValueError):
            self.det.get_trace_radec(self.model, 1.0, 91.0)
