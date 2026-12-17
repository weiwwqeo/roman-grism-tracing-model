"""Check reference membership, the shipped example and the fitted blue edges."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from roman_trace import Registration, TraceModel, __version__
from roman_trace.model import DATA

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_mask(self):
        m = json.loads((DATA / "v9.json").read_text())
        self.assertEqual(m["version"], "9.0.0")
        self.assertEqual(__version__.split(".")[0], m["version"].split(".")[0])
        self.assertEqual(set(m["detectors"]), set(map(str, range(1, 19))))
        self.assertTrue(all(len(b) == 45 for b in m["detectors"].values()))
        excluded = {f"G{i:02}" for i in range(1, 46, 5)}
        self.assertEqual(set(m["excluded"]), excluded)
        with (ROOT / "docs/exposure_audit.csv").open() as stream:
            audit = list(csv.DictReader(stream))
        self.assertEqual({a["exp"] for a in audit}, {f"G{i:02}" for i in range(1, 46)})
        self.assertEqual(set(m["exposures"]), {a["exp"] for a in audit} - excluded)
        self.assertEqual(sum(int(a["trace_points"]) for a in audit), m["n_points"])
        for a in audit:
            for col in ["trace_points", "native_points"]:
                self.assertEqual(int(a[col]) > 0, a["exp"] in m["exposures"])

    def test_example(self):
        d = ROOT / "notebooks/data"
        s = json.loads((d / "source.json").read_text())
        a = np.loadtxt(d / "centroids.csv", delimiter=",", skiprows=1)
        m = TraceModel(Registration.read(ROOT / "examples/G28.json"))
        args = (s["xref_fpa"], s["yref_fpa"], s["sca"], a[:, 0])
        for baseline, expected in [(True, 0.64091107), (False, 0.03839099)]:
            x, w = m.at_rows(*args, direct_xy=s["direct_xy"], baseline=baseline)
            self.assertTrue(np.isfinite(w).all())
            self.assertAlmostEqual(np.median(abs(a[:, 1] - x[0])), expected, places=6)

    def test_g28_registration(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("Install the demo extra for blue-edge registration")
        from roman_trace.registration import fit_edges

        e = pd.read_csv(ROOT / "notebooks/data/blue_edges.csv")
        self.assertEqual((len(e), e.sca.nunique()), (682, 18))
        r = fit_edges(e)
        saved = Registration.read(ROOT / "examples/G28.json")
        for key in vars(r):
            self.assertAlmostEqual(
                getattr(r, key), getattr(saved, key), places=7 if key == "theta_rad" else 4
            )
