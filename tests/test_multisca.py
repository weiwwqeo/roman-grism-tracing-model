"""Offline G28 regression with L2 sky coordinates and per-SCA WCS inversions."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from roman_trace import ExposureProjector, Grism, order2_dx

# Coordinates in each receiving SCA, including gap and far off-chip origins.
START = "2026-10-17T16:58:09.533"
FPA = (264.2699788717591, 73.06816591085924, 175.87294375677888)
ORIGIN = {
    4: (1.000011632721152, 748.6606150291937, -340.94184986440905),
    5: (1.0000118613768947, 2468.8176490643427, -1225.3862960566598),
    6: (1.0000120648223496, 2429.5154220640356, 3248.3602877279136),
    8: (1.0000116565333539, 2333.632244008438, -146.85172739441987),
    9: (1.0000118577931247, 2220.553601813018, 4262.083797126001),
}
STAR = (149867, 265.44319576631193, 73.17316977279923)
SECOND = (194007, 264.9714557074829, 73.26146813315738)
PARENT = (106750, 264.82840628382615, 73.08876357867476)


def detector(n):
    scale, x, y = ORIGIN[n]
    wcs = Mock()
    wcs.invert.side_effect = lambda ra, dec, **kw: (
        np.full_like(ra, x),
        np.full_like(dec, y),
    )
    return SimpleNamespace(sca=n, wcs=wcs, exposure=START, pointing=(*FPA, scale))


class MultiTests(unittest.TestCase):
    def setUp(self):
        self.l2 = {n: detector(n) for n in ORIGIN}
        p = patch(
            "roman_trace.multisca.open_l2", side_effect=lambda n: nullcontext(self.l2[n])
        )
        p.start()
        self.addCleanup(p.stop)

    def test_gap(self):
        with ExposureProjector([8, 9], "G28", allow_partial=True) as p:
            a = p.project(*STAR)
        t = a[149867, 1]
        self.assertEqual([s.sca for s in t.segments], [9, 8])
        self.assertTrue(all(not s.direct_on_detector for s in t.segments))
        self.assertEqual(t.gaps, [(564, 1237)])
        self.assertFalse(t.covered[564:1237].any())
        self.assertTrue(t.covered[[0, -1]].all())
        for s in t.segments:
            np.testing.assert_array_equal(s.wavs, t.grid[s.start : s.stop])
            np.testing.assert_allclose(s.x0 + s.dxs, s.x)
            np.testing.assert_allclose(s.y0 + s.dys, s.y)
            self.assertFalse(
                self.l2[s.sca].wcs.invert.call_args.kwargs["with_bounding_box"]
            )
        self.assertAlmostEqual(t.segments[0].x[0], 2056.37853807, places=6)

    def test_second_order(self):
        with ExposureProjector([5, 6], "G28", allow_partial=True) as p:
            t = p.project(*SECOND)[194007, 2]
        self.assertEqual(
            [(s.sca, s.mode) for s in t.segments], [(6, "blue"), (6, "gdps"), (5, "gdps")]
        )
        self.assertEqual(t.gaps, [(397, 803)])
        self.assertEqual(t.segments[0].wavs[-1], 1.15)
        s = t.segments[-1]
        self.assertLess(s.y0, -1200)
        np.testing.assert_allclose(
            [s.x[0], s.y[0]], [2324.03794984, 0.18829501], atol=1e-7, rtol=0
        )

    def test_custom_sampling_and_batch(self):
        kw = {
            "allow_partial": True,
            "wavelengths": {2: [1.033, 1.15, 1.1501]},
            "chunk_size": 1,
        }
        with ExposureProjector([4], "G28", **kw) as p:
            ids = [PARENT[0], "same position", 7]
            a = p.project(ids, [PARENT[1], PARENT[1], 261], [PARENT[2], PARENT[2], 72])
            self.assertEqual(len(a), 6)
            self.assertFalse(a[7, 2].covered.any())
            self.assertEqual(a[106750, 1].segments, ())
            self.assertEqual(p.project([], [], []), {})
            self.assertEqual(len(list(p.iter_segments(*PARENT))), 2)
        s, z = a[106750, 2].segments
        np.testing.assert_array_equal(s.x, a["same position", 2].segments[0].x)
        with ExposureProjector([4], "G28", blue=False, **kw) as p:
            raw = p.project(*PARENT)[106750, 2].segments[0]
        np.testing.assert_allclose(s.x - raw.x[:2], order2_dx(4, s.x0, s.y0, s.wavs))
        self.assertAlmostEqual(s.x[0] - raw.x[0], -5.07618524, places=5)
        np.testing.assert_array_equal(np.r_[s.y, z.y], raw.y)
        self.assertEqual(z.x[0], raw.x[-1])
        self.assertTrue(np.isnan(order2_dx(4, s.x0, s.y0, 1.16)))

    def test_margin_and_custom_model(self):
        model = Grism.exposure("G28", extended=True)
        with ExposureProjector(
            [9],
            "custom",
            model=model,
            orders=(1,),
            allow_partial=True,
            wavelengths={1: [1.01, 1.2, 1.35]},
            margin=15,
        ) as p:
            t = p.project(*STAR)[149867, 1]
            self.assertFalse(p.blue)
        self.assertEqual([s.mode for s in t.segments], ["extended", "pfac"])
        np.testing.assert_array_equal(t.covered, [True, True, False])
        self.assertEqual(len(t.segments[1].x), 2)

    def test_inputs(self):
        for kw in [
            {"orders": (0,)},
            {"wavelengths": {1: [1.1, 1.0]}},
            {"wavelengths": {2: [1.92]}},
            {"chunk_size": 0},
        ]:
            with self.assertRaises(ValueError):
                ExposureProjector([4], "G28", **kw)
        with self.assertRaises(ValueError):
            ExposureProjector([4], "G26")
        for paths in [[4], [4, 4]]:
            with self.assertRaises(ValueError), ExposureProjector(paths, "G28"):
                pass
        with ExposureProjector([4], "G28", allow_partial=True) as p:
            for args in [
                ([1, 1], [0, 1], [0, 1]),
                (1, 0, 91),
                (1, np.nan, 1),
                ([0, 1], 1, 2),
            ]:
                with self.assertRaises(ValueError):
                    p.project(*args)
        with self.assertRaises(RuntimeError):
            p.project(*PARENT)
        self.l2[5].exposure = "wrong"
        with (
            self.assertRaises(ValueError),
            ExposureProjector([4, 5], "G28", allow_partial=True),
        ):
            pass
