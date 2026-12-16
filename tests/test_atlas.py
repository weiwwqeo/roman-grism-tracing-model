"""Test the optional notebook graphics without fetching any survey files."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    all(importlib.util.find_spec(pkg) for pkg in ("pandas", "matplotlib")),
    "Requires the demo extra",
)
class AtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "atlas", ROOT / "notebooks/trace_atlas.py"
        )
        cls.atlas = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.atlas)
        cls.model, cls.blocks = cls.atlas.load_g01()

    def test_samples(self):
        self.assertEqual(set(self.blocks), set(range(1, 19)))
        self.assertEqual(sum(len(b["x0"]) for b in self.blocks.values()), 1264)
        self.assertEqual(sum(b["count"] for b in self.blocks.values()), 15721)
        for b in self.blocks.values():
            self.assertTrue((np.isfinite(b["obs"]).sum(1) >= 6).all())
            np.testing.assert_allclose(
                self.atlas.magnified_x(b["x"], b["y"], 1), b["x"], atol=1e-10, rtol=0
            )
            line = self.atlas.magnified_x(b["x"], b["y"], 0)
            display = self.atlas.magnified_x(b["x"], b["y"], 50)
            np.testing.assert_allclose(
                display - line, 50 * (b["x"] - line), atol=1e-10, rtol=0
            )
            np.testing.assert_allclose((display - b["x"]).mean(1), 0, atol=2e-9)

    def test_intercepts(self):
        b = self.blocks[3]
        self.assertEqual((len(b["x0"]), b["count"]), (76, 923))
        self.assertTrue(np.isfinite(self.atlas.l2_intercepts(self.model, b)).all())
        gx, gy, field = self.atlas.field_grid(self.model, 3)
        self.assertTrue(np.isfinite(field).all())
        self.assertEqual(gx.shape, gy.shape)
        self.assertLess(field[17, -1], field[17, 0])
