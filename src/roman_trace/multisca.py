"""Source-based Roman G150 projection across the detectors of one exposure."""

import json
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

from .grism import Grism
from .l2 import open_l2
from .model import DATA, SCALE, configuration, direct, sky_to_fpa
from .order2 import _optics, _project, order2_dx


@dataclass(frozen=True)
class TraceSegment:
    """One run of samples on one receiving SCA, with a single calibration convention."""

    exposure: str
    source_id: int | str
    order: int
    sca: int
    mode: str
    start: int
    x0: float
    y0: float
    x: np.ndarray
    y: np.ndarray
    wavs: np.ndarray

    @property
    def stop(self):
        return self.start + len(self.wavs)

    @property
    def dxs(self):
        return self.x - self.x0

    @property
    def dys(self):
        return self.y - self.y0

    @property
    def on_detector(self):
        return _inside(self.x, self.y, 0)

    @property
    def direct_on_detector(self):
        return bool(_inside(self.x0, self.y0, 0))


def _inside(x, y, margin):
    return (x >= -margin) & (x < 4088 + margin) & (y >= -margin) & (y < 4088 + margin)


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


@dataclass(frozen=True)
class OrderTrace:
    """The requested wavelength grid and its separate segments for one source and order."""

    grid: np.ndarray
    segments: tuple[TraceSegment, ...]

    @property
    def covered(self):
        mask = np.zeros(len(self.grid), bool)
        for s in self.segments:
            mask[s.start : s.stop] |= s.on_detector
        return mask

    @property
    def gaps(self):
        """Half-open grid index ranges without coverage between observed samples."""
        return [
            (int(i), int(j)) for i, j in _runs(~self.covered) if i and j < len(self.grid)
        ]


def _catalog(source_id, ra, dec):
    ids = np.atleast_1d(np.asarray(source_id, dtype=object))
    ra, dec = [np.atleast_1d(np.asarray(v, float)) for v in (ra, dec)]
    if ids.ndim != 1 or ids.shape != ra.shape or ids.shape != dec.shape:
        raise ValueError("Supply matching one-dimensional source IDs, RA and Dec")
    if any(not isinstance(i, (int, str, np.integer)) or isinstance(i, bool) for i in ids):
        raise ValueError("Source IDs must be integers or strings")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate source ID in catalogue")
    if not np.isfinite(ra + dec).all() or np.any(abs(dec) > 90):
        raise ValueError("Expected finite RA and Dec in degrees, |Dec| <= 90")
    return ids, ra, dec


def _grids(orders, wavelengths, model):
    orders = tuple(orders)
    if not orders or len(set(orders)) != len(orders) or set(orders) - {1, 2}:
        raise ValueError("Select one or both orders from (1, 2) without duplicates")
    custom = {} if wavelengths is None else wavelengths
    if set(custom) - set(orders):
        raise ValueError("Supply grids only for requested orders")
    grids = {}
    for order in orders:
        lo, hi = (1.065, 1.835) if order == 1 else (0.99, 1.918)
        if order in custom:
            w = np.array(custom[order], float, copy=True)
            if order == 1:
                lo, hi = model.interval
        else:
            w = np.linspace(lo, hi, round((hi - lo) * 2000) + 1).round(9)
        if (
            w.ndim != 1
            or not w.size
            or not np.all((lo <= w) & (w <= hi))
            or not np.all(np.diff(w) > 0)
        ):
            raise ValueError(f"Order +{order} needs an increasing grid in [{lo}, {hi}] um")
        w.setflags(write=False)
        grids[order] = w
    return grids


class ExposureProjector:
    """Open one exposure once and project any number of catalogue batches.

    Use as a context manager. Without model, exposure selects a saved PFAC
    registration. A supplied Grism uses its own registration. Partial mosaics
    require explicit allow_partial=True. Positions and margins are L2 pixels.
    """

    def __init__(
        self,
        paths,
        exposure,
        *,
        model=None,
        orders=(1, 2),
        wavelengths=None,
        allow_partial=False,
        blue=None,
        margin=0.0,
        chunk_size=128,
    ):
        self.paths = tuple(paths)
        self.exposure = exposure
        self.expected_start = None
        if model is None:
            model = Grism.exposure(exposure)
            self.expected_start = json.loads((DATA / "pfac_start.json").read_text())[
                exposure
            ]
        if not isinstance(model, Grism):
            raise TypeError("Supply a calibrated Grism instance")
        self.model = model
        self.blue = (self.expected_start is not None) if blue is None else bool(blue)
        self.grids = _grids(orders, wavelengths, model)
        if not np.isfinite(margin) or margin < 0 or margin > 512:
            raise ValueError("Expected a margin between 0 and 512 L2 pixels")
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        self.margin = margin
        self.chunk_size = chunk_size
        self.allow_partial = allow_partial
        self._stack = None
        self._detectors = {}

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("Projector already open")
        detectors = {}
        start = self.expected_start
        with ExitStack() as stack:
            for path in self.paths:
                det = stack.enter_context(open_l2(path))
                if start is None:
                    start = det.exposure
                if det.exposure != start:
                    raise ValueError(f"L2 exposure mismatch: {det.exposure} vs {start}")
                if det.sca in detectors:
                    raise ValueError(f"Duplicate SCA {det.sca}")
                detectors[det.sca] = det
            if not detectors or (not self.allow_partial and len(detectors) != 18):
                raise ValueError(
                    "Expected all 18 SCAs. Set allow_partial=True for a subset"
                )
            self._detectors = detectors
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        stack, self._stack = self._stack, None
        self._detectors = {}
        return stack.__exit__(*exc)

    @property
    def scas(self):
        return tuple(sorted(self._detectors))

    def project(self, source_id, ra, dec):
        """Return {(ID, order): OrderTrace}, including empty results."""
        ids, ra, dec = _catalog(source_id, ra, dec)
        groups = {(i, o): [] for i in ids for o in self.grids}
        for s in self._iterate(ids, ra, dec):
            groups[s.source_id, s.order].append(s)
        return {
            key: OrderTrace(
                self.grids[key[1]], tuple(sorted(items, key=lambda s: (s.start, s.sca)))
            )
            for key, items in groups.items()
        }

    def iter_segments(self, source_id, ra, dec):
        """Stream occupied segments in receiving SCA order, omitting empty pairs."""
        yield from self._iterate(*_catalog(source_id, ra, dec))

    def _iterate(self, ids, ra, dec):
        if self._stack is None:
            raise RuntimeError("Use ExposureProjector inside a with block")
        if not len(ids):
            return
        for sca in self.scas:
            det = self._detectors[sca]
            sky = sky_to_fpa(ra, dec, *det.pointing)
            fx, fy = self.model.registration.apply(sky[0] / SCALE, sky[1] / SCALE)
            candidates = {}
            optics = None
            if 1 in self.grids:
                # Same finite optical domain as Grism.predict, including off-chip origins.
                a, b = direct(sca, fx, fy)
                candidates[1] = np.isfinite(a + b)
            if 2 in self.grids:
                optics, (xl, xh, yl, yh) = _optics(fx, fy, self.grids[2])
                cx, cy = configuration()["detector_model"]["xy_centers"][sca]
                # distort() is only defined inside +/- 30.445 mm of the SCA centre.
                candidates[2] = (
                    (xl <= cx + 30.45)
                    & (xh >= cx - 30.45)
                    & (yl <= cy + 30.45)
                    & (yh >= cy - 30.45)
                )
            # Invert only after focal-plane selection. Never require the direct
            # position to fall on a detector, even on a different SCA.
            keep = np.flatnonzero(np.logical_or.reduce(list(candidates.values())))
            if not len(keep):
                continue
            x0, y0 = [
                np.asarray(v, float).reshape(-1)
                for v in det.wcs.invert(ra[keep], dec[keep], with_bounding_box=False)
            ]
            if not np.isfinite(x0 + y0).all():
                raise ValueError(f"Non-finite undispersed WCS position on WFI{sca:02d}")
            for order, w in self.grids.items():
                selected = np.flatnonzero(candidates[order][keep])
                for first in range(0, len(selected), self.chunk_size):
                    loc = selected[first : first + self.chunk_size]
                    idx = keep[loc]
                    a, b = x0[loc], y0[loc]
                    if order == 1:
                        x, y = self.model.predict(
                            sky[0][idx], sky[1][idx], sca, w, direct_xy=(a, b)
                        )
                        special = np.broadcast_to((w < 1.065) | (w > 1.835), x.shape)
                        modes = ("pfac", "extended")
                    else:
                        x, y = _project(sca, optics, idx)
                        special = np.zeros(x.shape, bool)
                        if self.blue:
                            dx = order2_dx(sca, a[:, None], b[:, None], w)
                            special = np.isfinite(dx)
                            x[special] += dx[special]
                        modes = ("gdps", "blue")
                    visible = _inside(x, y, self.margin)
                    for j in np.flatnonzero(visible.any(axis=1)):
                        for left, right in _runs(visible[j]):
                            # Never draw a line between corrected and fallback samples.
                            cuts = (
                                left + 1 + np.flatnonzero(np.diff(special[j, left:right]))
                            )
                            for start, stop in zip(np.r_[left, cuts], np.r_[cuts, right]):
                                yield TraceSegment(
                                    self.exposure,
                                    ids[idx[j]],
                                    order,
                                    sca,
                                    modes[int(special[j, start])],
                                    int(start),
                                    float(a[j]),
                                    float(b[j]),
                                    x[j, start:stop].copy(),
                                    y[j, start:stop].copy(),
                                    w[start:stop],
                                )
