"""PFAC point-source calibration of the Roman GRISM +1 order."""

import json
from functools import lru_cache

import numpy as np

from .geometry import correction
from .model import (
    DATA,
    SCALE,
    WAVE,
    Registration,
    TraceModel,
    _invert_rows,
    native_position,
    projection,
    sca_id,
    vectors,
)


@lru_cache
def _calibration():
    return json.loads((DATA / "pfac.json").read_text())


def wavelength_offset_nm(sca, x, y):
    """Additive shift of the registered native axis in nm. Off chip use zero point only."""
    n = sca_id(sca)
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    if not np.isfinite(x + y).all():
        raise ValueError("Nonfinite direct position")
    par = _calibration()
    a, b, c = par["planes_nm"][n - 1]
    inside = (x >= 0) & (x <= 4087) & (y >= 0) & (y <= 4087)
    plane = a + b * (x - 2044) / 2044 + c * (y - 2044) / 2044
    return par["zero_nm"] + np.where(inside, plane, 0.0)


class Grism(TraceModel):
    """Calibrated GRISM +1. Supply a registration fitted with calibrated=True.

    All wavelength inputs and outputs are vacuum micrometres. extended=True
    permits unvalidated edge samples for rendering detector backgrounds.
    """

    def __init__(self, registration, *, extended=False):
        par = _calibration()
        super().__init__(registration, coefficients=par["detectors"])
        self.interval = (0.99, 1.93) if extended else tuple(par["range_um"])

    @classmethod
    def exposure(cls, exp, *, extended=False):
        """Use a saved pointing for one of the 36 retained Dataset O PFAC exposures."""
        table = _calibration()["pfac_pointing"]
        if exp not in table:
            raise ValueError("Unknown or excluded PFAC exposure")
        return cls(Registration(**table[exp]), extended=extended)

    def predict(
        self,
        xref_fpa,
        yref_fpa,
        sca,
        wavelength=WAVE,
        *,
        direct_xy=None,
        baseline=False,
        wavelength_xy=None,
    ):
        """Project a shared calibrated grid. baseline=True uses native GDPS only.

        For morphology derivatives, hold the wavelength solution at the
        source centroid with wavelength_xy=(x0,y0) while moving direct_xy.
        """
        if baseline:
            return super().predict(
                xref_fpa, yref_fpa, sca, wavelength, direct_xy=direct_xy, baseline=True
            )
        n = sca_id(sca)
        w = np.atleast_1d(np.asarray(wavelength, float))
        lo, hi = self.interval
        if w.ndim != 1 or not w.size or not np.all((w >= lo) & (w <= hi)):
            raise ValueError(f"Expected a 1D wavelength grid in [{lo}, {hi}] um")
        u, v = vectors(xref_fpa, yref_fpa)
        fx, fy = u / SCALE, v / SCALE
        a, b = native_position(n, fx, fy) if direct_xy is None else vectors(*direct_xy)
        if len(a) != len(u):
            raise ValueError("Supply one direct position per source")
        # Forward projection consumes native wavelengths. Row inversion below
        # interpolates against the calibrated labels, so no second shift is needed.
        cx, cy = (a, b) if wavelength_xy is None else vectors(*wavelength_xy)
        if len(cx) != len(u):
            raise ValueError("Supply one wavelength reference per source")
        native = w[None, :] - wavelength_offset_nm(n, cx, cy)[:, None] / 1000
        x, y = projection(n, *self.registration.apply(fx, fy), native)
        return x + correction(self.beta[str(n)], a, b, y), y

    def at_rows(self, xref_fpa, yref_fpa, sca, rows, *, direct_xy=None, baseline=False):
        """Return detector x and calibrated wavelength at absolute detector rows."""
        if baseline:
            return super().at_rows(
                xref_fpa, yref_fpa, sca, rows, direct_xy=direct_xy, baseline=True
            )
        wave = np.linspace(*self.interval, 257)
        x, y = self.predict(xref_fpa, yref_fpa, sca, wave, direct_xy=direct_xy)
        return _invert_rows(x, y, wave, rows)
