"""A vectorized evaluator for the 20261214 SSC calibration, GRISM +1 only."""

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from numpy.polynomial.polynomial import polyval, polyval2d
from scipy.interpolate import CubicSpline

from .geometry import correction

DATA = Path(__file__).parent / "data"
SCALE = 0.11 / 3600
WAVE = np.linspace(1.065, 1.835, 15)


@dataclass(frozen=True)
class Registration:
    """Rigid motion in FPA equivalent pixels, angle in radians about WFI_CEN."""

    dx_fpa: float
    dy_fpa: float
    theta_rad: float

    def __post_init__(self):
        if not np.isfinite([self.dx_fpa, self.dy_fpa, self.theta_rad]).all():
            raise ValueError("Non-finite registration")

    def apply(self, x, y):
        c, s = np.cos(self.theta_rad), np.sin(self.theta_rad)
        return c * x - s * y + self.dx_fpa, s * x + c * y + self.dy_fpa

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def write(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")


@lru_cache
def configuration():
    raw = (DATA / "roman_wfi_grism_optmodel_20261214.yaml").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "915b992c4f225036703bdf9b939e65efa10f5562d5317f8a9690fde49d385260"
    ):
        raise ValueError("GDPS configuration does not match v9")
    return yaml.safe_load(raw)["roman"]


def sca_id(sca):
    if isinstance(sca, str) and sca.upper().startswith("WFI"):
        sca = sca[3:]
    n = int(sca)
    if not 1 <= n <= 18 or float(sca) != n:
        raise ValueError("SCA must be an integer from 1 to 18")
    return n


def vectors(x, y):
    a, b = np.broadcast_arrays(
        np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    )
    if a.ndim != 1 or not a.size or not np.isfinite(a + b).all():
        raise ValueError("Expected finite scalar or 1D positions")
    return a, b


def sky_to_fpa(ra, dec, pointing_ra, pointing_dec, pointing_pa, va_scale_factor):
    """Gnomonic field angles in degrees, rotated to the WFI reference frame."""
    dra = np.deg2rad(np.asarray(ra) - pointing_ra)
    d, d0, pa = map(np.deg2rad, [dec, pointing_dec, pointing_pa])
    den = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(dra)
    if np.any(den <= 0) or va_scale_factor <= 0:
        raise ValueError("Invalid WFI pointing or velocity scale")
    east = np.cos(d) * np.sin(dra)
    north = np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(dra)
    factor = 180 / np.pi / den / va_scale_factor
    return factor * (east * np.cos(pa) - north * np.sin(pa)), factor * (
        east * np.sin(pa) + north * np.cos(pa)
    )


def distort(n, x, y, inverse=False):
    # The pinned YAML defines the polynomials on normalized, CRPIX-relative pixels.
    par = configuration()["detector_model"]["chip_distortion"][n]
    valid = (x > -1000) & (x < 5088) & (y > -1000) & (y < 5088)
    p, q = (np.where(valid, (v - 2044.5) / 4088, np.nan) for v in (x, y))
    suffix = "_inv_ij_coeff" if inverse else "_ij_coeff"
    return tuple(
        2044.5 + 4088 * polyval2d(p, q, par[axis + "dist" + suffix]) for axis in "xy"
    )


def mpa_to_sca(n, x, y):
    a, b = configuration()["detector_model"]["xy_centers"][n]
    return distort(n, 2044.5 - 100 * (x - a), 2044.5 + 100 * (y - b))


def direct(n, fx, fy):
    return mpa_to_sca(n, fx / 100, fy / 100)


def projection(n, fx, fy, wave):
    """GDPS width-one convention, FPA inputs in equivalent pixels."""
    model = configuration()["optical_model"]
    p = model["orders"]["1"]
    # SSC evaluates the width-one reference after both detector transforms.
    x, y = distort(n, *direct(n, fx, fy), inverse=True)
    a, b = configuration()["detector_model"]["xy_centers"][n]
    u = (100 * a + 2044.5 - x) * SCALE
    v = (100 * b + y - 2044.5) * SCALE

    def series(name):
        return polyval2d(
            u, v, np.moveaxis(np.asarray(p[name + "_ijk_coeff"], float), 0, -1)
        )

    dw = np.asarray(wave) - model["wl_reference"]
    # A calibrated wavelength grid maps to a different native grid per source.
    ids = series("ids")
    if dw.ndim == 2:
        dy = polyval(dw, ids[:, :, None], tensor=False)
    else:
        dy = polyval(dw, ids)
    dx = polyval(dy, series("crv")[:, :, None], tensor=False)
    mx, my = (polyval2d(u, v, p[c + "map_ij_coeff"])[:, None] for c in "xy")
    return mpa_to_sca(n, mx + dx, my + dy)


class TraceModel:
    """Predict a centerline for each source. Inputs are unregistered FPA angles in degrees."""

    def __init__(self, registration, *, coefficients=None):
        if not isinstance(registration, Registration):
            raise TypeError(
                "Provide a Registration, explicitly use Registration(0,0,0) for an unregistered frame"
            )
        self.registration = registration
        self.beta = (
            json.loads((DATA / "v9.json").read_text())["detectors"]
            if coefficients is None
            else coefficients
        )

    def predict(
        self,
        xref_fpa,
        yref_fpa,
        sca,
        wavelength=WAVE,
        *,
        direct_xy=None,
        baseline=False,
    ):
        """Return x and y arrays of shape (N, M), SCA pixels, wavelengths in µm."""
        n = sca_id(sca)
        w = np.atleast_1d(np.asarray(wavelength, float))
        if w.ndim != 1 or w.size == 0 or not np.all((w >= 0.985) & (w <= 1.94)):
            raise ValueError(
                "Use a 1D µm grid from 0.985 to 1.94. Validated interval is 1.065 to 1.835."
            )
        u, v = vectors(xref_fpa, yref_fpa)
        fx, fy = u / SCALE, v / SCALE
        x, y = projection(n, *self.registration.apply(fx, fy), w)
        if not baseline:
            a, b = native_position(n, fx, fy) if direct_xy is None else vectors(*direct_xy)
            if len(a) != len(u):
                raise ValueError("Supply one direct position per source")
            x = x + correction(self.beta[str(n)], a, b, y)
        return x, y

    def get_trace(self, x, y, detector, *, wavelength=None, rows=None):
        """Return dxs, dys (px) and wavs (µm) relative to native direct pixels.

        Default sampling is one point per integer row in 1.065–1.835 µm.
        Alternatively provide wavelengths or absolute rows. For the actual
        exposure GWCS use Detector.get_trace instead of the bundled mapping.
        """
        n = sca_id(detector)
        return self._offsets(x, y, n, pixel_to_fpa(x, y, n), wavelength, rows)

    def _offsets(self, x, y, n, field, wavelength, rows):
        single = np.ndim(x) == np.ndim(y) == 0
        x0, y0 = vectors(x, y)
        if wavelength is not None:
            if rows is not None:
                raise ValueError("Specify either wavelength or rows")
            xx, yy = self.predict(*field, n, wavelength, direct_xy=(x0, y0))
            w = np.broadcast_to(np.asarray(wavelength, float), xx.shape).copy()
        else:
            if rows is None:
                grid = np.linspace(WAVE[0], WAVE[-1], 257)
                gx, gy = self.predict(*field, n, grid, direct_xy=(x0, y0))
                yy = _integer_rows(gx, gy)
                xx, w = _invert_rows(gx, gy, grid, yy)
            else:
                xx, w = self.at_rows(*field, n, rows, direct_xy=(x0, y0))
                yy = np.broadcast_to(np.asarray(rows, float), xx.shape)
            yy = np.where(np.isfinite(w), yy, np.nan)
        result = xx - x0[:, None], yy - y0[:, None], w
        return tuple(a[0] for a in result) if single else result

    def get_beam_trace(
        self,
        xref_fpa,
        yref_fpa,
        sca,
        order="1",
        width=1,
        *,
        wavelength=WAVE,
        direct_xy=None,
    ):
        """GDPS-style subset with one (1, M) centerline per input source."""
        if str(order) not in ("1", "+1") or width != 1:
            raise ValueError("Only GRISM order +1, width=1 is calibrated")
        x, y = self.predict(xref_fpa, yref_fpa, sca, wavelength, direct_xy=direct_xy)
        w = np.atleast_1d(np.asarray(wavelength, float))[None, :]
        return [
            {
                "sca": sca_id(sca),
                "order": "1",
                "width": 1,
                "trace_sca_x": a[None, :],
                "trace_sca_y": b[None, :],
                "trace_wvl": w.copy(),
            }
            for a, b in zip(x, y)
        ]

    def at_rows(self, xref_fpa, yref_fpa, sca, rows, *, direct_xy=None, baseline=False):
        """Invert y(λ) for shared row vector or one vector per source. No extrapolation."""
        grid = np.linspace(0.985, 1.94, 129)
        x, y = self.predict(
            xref_fpa, yref_fpa, sca, grid, direct_xy=direct_xy, baseline=baseline
        )
        return _invert_rows(x, y, grid, rows)


def _integer_rows(x, y):
    """Cover the modelled interval per source, padding shorter spectra with NaN."""
    valid = np.isfinite(x + y)
    start = np.ceil(np.min(y, where=valid, initial=np.inf, axis=1))
    stop = np.floor(np.max(y, where=valid, initial=-np.inf, axis=1))
    count = np.maximum(0, stop - start + 1).astype(int)
    index = np.arange(count.max())
    return np.where(index < count[:, None], start[:, None] + index, np.nan)


def _invert_rows(x, y, grid, rows):
    rows = np.atleast_1d(np.asarray(rows, float))
    if rows.ndim not in (1, 2):
        raise ValueError("Rows must be scalar, 1D or 2D")
    r = np.broadcast_to(rows, (len(x), rows.shape[-1]))
    ans = np.full((*r.shape, 2), np.nan)
    for i, (u, v) in enumerate(zip(x, y)):
        ok = np.isfinite(u + v)
        if ok.sum() >= 2 and np.all(np.diff(v[ok]) > 0):
            ans[i] = CubicSpline(
                v[ok], np.column_stack((u[ok], grid[ok])), extrapolate=False
            )(r[i])
    return ans[:, :, 0], ans[:, :, 1]


def native_design(n, fx, fy):
    """Triangular degree-six fit of the inverse WFI_CEN GWCS for the FPA-only API."""
    cx, cy = configuration()["detector_model"]["xy_centers"][n]
    u = (cx * 100 - fx) / 2500
    v = (fy - cy * 100) / 2500
    return np.polynomial.legendre.legvander2d(u, v, [6, 6])[
        :, [7 * i + j for i in range(7) for j in range(7 - i)]
    ]


@lru_cache
def native_map():
    return json.loads((DATA / "native.json").read_text())


def native_position(n, fx, fy):
    return (native_design(n, fx, fy) @ np.array(native_map()[str(n)])).T


def pixel_to_fpa(x, y, detector):
    """Approximate unregistered WFI_CEN angles (degrees) from zero-based L2 pixels."""
    n = sca_id(detector)
    x0, y0 = vectors(x, y)
    cx, cy = configuration()["detector_model"]["xy_centers"][n]
    fx, fy = 100 * cx + 2044.5 - x0, 100 * cy - 2044.5 + y0
    # Invert the nearly affine native map. Detector x has opposite parity to FPA x.
    for _ in range(12):
        a, b = native_position(n, fx, fy)
        if np.max(np.hypot(a - x0, b - y0)) < 1e-8:
            return fx * SCALE, fy * SCALE
        fx += a - x0
        fy += y0 - b
    raise ValueError(f"Native pixel inversion failed on WFI{n:02d}")


def get_trace(x, y, detector, *, registration=None, wavelength=None, rows=None):
    """Return (dxs, dys, wavs) for GRISM +1. Omit registration for nominal geometry.

    Use zero-based undispersed x, y on one detector (1–18 or WFI01–WFI18).
    Scalar inputs return three 1D arrays. A batch returns three (N, M) arrays,
    padded with NaN for unequal lengths. Off-chip samples are retained.
    """
    if registration is None:
        registration = Registration(0, 0, 0)
    return TraceModel(registration).get_trace(
        x, y, detector, wavelength=wavelength, rows=rows
    )
