"""Registered GDPS +2 projection and the empirical PFAC blue-end column shift."""

import json
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import legvander
from numpy.polynomial.polynomial import polyval, polyval2d

from .model import DATA, SCALE, configuration, mpa_to_sca, sca_id


@lru_cache
def _blue():
    return json.loads((DATA / "order2_blue.json").read_text())


def order2_dx(sca, x0, y0, wavelength):
    """Add to registered GDPS +2 columns once. Broadcast inputs, return NaN outside support."""
    n = sca_id(sca)
    par = _blue()
    x, y, w = np.broadcast_arrays(*[np.asarray(a, float) for a in (x0, y0, wavelength)])
    result = np.full(x.shape, np.nan)
    ok = np.ones(x.shape, dtype=bool)
    for a, (lo, hi) in zip((x, y, w), par["bounds"]):
        ok &= (a >= lo) & (a <= hi)
    if not ok.any():
        return result
    # Evaluate the spatial terms once per source for a source-by-wavelength grid.
    degree, spectral = par["degrees"]
    a, b = np.broadcast_arrays(np.asarray(x0, float), np.asarray(y0, float))
    a, b = [legvander(t.ravel(), degree) for t in ((a - 2044) / 2044, (b - 1600) / 2050)]
    field = np.stack(
        [a[:, d - j] * b[:, j] for d in range(degree + 1) for j in range(d + 1)], axis=1
    )
    coeff = np.asarray(par["coeff"][str(n)]).reshape(spectral + 1, -1)
    terms = (coeff @ field.T).reshape((spectral + 1,) + np.broadcast(x0, y0).shape)
    value = np.polynomial.legendre.legval((w - 1.065) / 0.075, terms, tensor=False)
    return np.where(ok & (np.abs(value) < 19), value, np.nan)


def _bounds(c, radius):
    # For |t| <= radius bound the nonconstant terms by their absolute sum.
    size = np.zeros_like(c[0])
    for term in c[:0:-1]:
        size = (size + abs(term)) * radius
    return c[0] - size, c[0] + size


def _optics(fx, fy, w):
    """Per-source coefficients and conservative focal-plane boxes, in mm."""
    om = configuration()["optical_model"]
    p = om["orders"]["2"]
    u, v = fx * SCALE, fy * SCALE

    def coeff(name):
        return polyval2d(
            u, v, np.moveaxis(np.asarray(p[name + "_ijk_coeff"], float), 0, -1)
        )

    ids, crv = coeff("ids"), coeff("crv")
    mx, my = [polyval2d(u, v, p[axis + "map_ij_coeff"]) for axis in "xy"]
    dw = w - om["wl_reference"]
    ymin, ymax = _bounds(ids, np.max(np.abs(dw)))
    xmin, xmax = _bounds(crv, np.maximum(abs(ymin), abs(ymax)))
    return (mx, my, ids, crv, dw), (mx + xmin, mx + xmax, my + ymin, my + ymax)


def _project(sca, optics, idx):
    mx, my, ids, crv, dw = optics
    dy = polyval(dw, ids[:, idx])
    dx = polyval(dy, crv[:, idx, None], tensor=False)
    return mpa_to_sca(sca, mx[idx, None] + dx, my[idx, None] + dy)
