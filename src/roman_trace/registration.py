"""Measure and register blue edges only. There is no detector or full-spectrum fit here."""

import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d as gf
from scipy.optimize import least_squares

from .l2 import open_l2
from .model import DATA, SCALE, Registration, projection, sca_id

EDGES = (
    pd.read_csv(DATA / "WFI_grism_edge_wavelengths.ecsv", comment="#")
    .set_index("SCA")
    .Grism_blue
    / 1000
)


def cutouts(detector, stars):
    a = stars.copy()
    n = detector.sca
    fx, fy = [v / SCALE for v in detector.field(a.x, a.y)]
    x, y = projection(n, fx, fy, EDGES[n] + np.array([0, 0.025]))
    keep = (x[:, 0] > 48) & (x[:, 0] < 4039) & (y[:, 0] > 96) & (y[:, 0] < 3991)
    a = a[keep].copy()
    a["sca"] = n
    a["fx"], a["fy"] = fx[keep], fy[keep]
    a["x0"], a["y0"] = x[keep, 0], y[keep, 0]
    a["slope"] = (x[keep, 1] - x[keep, 0]) / (y[keep, 1] - y[keep, 0])
    xx = np.rint(a.x0.values).astype(int)[:, None, None] + np.arange(-44, 45)
    yy = np.rint(a.y0.values).astype(int)[:, None, None] + np.arange(-85, 86)[None, :, None]
    d = detector.roman["data"][yy, xx].copy()
    d[(detector.roman["dq"][yy, xx] & 3) != 0] = np.nan
    return a, d


def initial(a, d):
    good = (~a.test & (a.mag < 18.5) & (a.mag > 15.5)).values
    h = d[good][:, ::2, ::2]
    b = np.nanmedian(h, axis=(1, 2))
    scale = np.nanmedian(abs(h - b[:, None, None]), axis=(1, 2))
    im = np.nanmedian(
        np.clip(
            (d[good] - b[:, None, None]) / np.maximum(scale[:, None, None], 0.005),
            -8,
            80,
        ),
        axis=0,
    )
    blur = gf(im, 1, axis=1)
    fil = gf(blur, 2.5, order=1, axis=0)
    j, i = np.unravel_index(np.nanargmax(fil[25:-30, 9:-9]), fil[25:-30, 9:-9].shape)
    return i + 9 - 44, j + 25 - 85, im


def measure(a, d):
    x, y, _ = initial(a, d)
    a["seed_x"] = x
    a["seed_y"] = y
    # Regrid about the integer seed, using only the nominal local trace slope.
    u = np.arange(-14, 15)
    v = np.arange(-36, 41)
    t = a.slope.values
    ii = np.arange(len(a))[:, None, None]
    ix = 44 + x + u[None, None, :] + t[:, None, None] * v[None, :, None]
    iy = (85 + y + v)[None, :, None]
    if not (ix.min() >= 0 and ix.max() < 88 and iy.min() >= 0 and iy.max() < 171):
        raise ValueError("Blue-edge seed outside the supported search window")
    lo = ix.astype(int)
    f = ix - lo
    z = (1 - f) * d[ii, iy, lo] + f * d[ii, iy, lo + 1]
    # Subtract the sky along each row and any persistent crossing trace.
    z -= np.nanmedian(z[:, :, abs(u) >= 9], axis=2, keepdims=True)
    z -= np.nanmedian(z[:, v <= -18], axis=1, keepdims=True)

    def center(prof):
        power = np.nan_to_num(prof, nan=-np.inf)
        peak = np.where(abs(u) <= 6, power, -np.inf).argmax(1)
        xcen = u[peak].astype(float)
        for _ in range(7):
            w = np.exp(-0.5 * ((u - xcen[:, None]) / 1.6) ** 2) * np.maximum(power, 0.0)
            xcen = (w @ u) / w.sum(1)
        return xcen

    xc = center(np.nanmedian(z[:, (v >= 11) & (v <= 29)], axis=1))
    # A matched cross-dispersion profile gives a high-S/N one-dimensional step.
    w = np.exp(-0.5 * ((u - xc[:, None]) / 1.8) ** 2)
    weight = np.sum(np.isfinite(z) * w[:, None, :], axis=2)
    signal = np.nansum(w[:, None, :] * z, axis=2) / weight
    signal[weight < 0.70 * w.sum(1)[:, None]] = np.nan
    valid = np.isfinite(signal)
    sm = gf(np.nan_to_num(signal), 2.5, axis=1) / np.maximum(
        gf(valid.astype(float), 2.5, axis=1), 1.0e-6
    )
    grad = np.gradient(sm, axis=1)
    j = np.where(abs(v) <= 13, grad, -np.inf).argmax(1)
    h = np.arange(len(a))
    left, peak, right = [grad[h, j + b] for b in (-1, 0, 1)]
    yc = v[j] + np.clip(0.5 * (right - left) / (2 * peak - left - right), -0.5, 0.5)
    r = v[None, :] - yc[:, None]

    def profile(l, h):
        return np.nanmedian(np.where(((r >= l) & (r <= h))[:, :, None], z, np.nan), axis=1)

    prof = profile(5, 26) - profile(-22, -7)
    xc = center(prof)
    delta = abs(center(profile(5, 14)) - center(profile(15, 26)))
    arg = np.where(abs(u) <= 6, np.nan_to_num(prof, nan=-np.inf), -np.inf).argmax(1)
    top = prof[h, arg]
    alt = np.nanmax(np.where((abs(u - xc[:, None]) >= 4) & (abs(u) <= 11), prof, 0), axis=1)
    sky = np.nanmedian(abs(prof[:, abs(u) >= 8]), axis=1) * 1.4826
    prior = np.where((r >= -24) & (r <= -7), signal, np.nan)
    base = np.nanmedian(prior, axis=1)
    noise = 1.4826 * np.nanmedian(abs(prior - base[:, None]), axis=1)
    height = np.nanmedian(np.where((r >= 7) & (r <= 25), signal, np.nan), axis=1) - base
    a["xm"] = np.rint(a.x0) + x + xc + t * yc
    a["ym"] = np.rint(a.y0) + y + yc
    a["sx"] = top / np.maximum(sky, 0.005)
    a["sy"] = height / np.maximum(noise, 0.005)
    a["gradient"] = peak / height
    a["alt"] = alt / top
    a["split_dx"] = delta
    a["valid"] = (valid & (abs(r) <= 10)).sum(1)
    a["quality"] = (
        (a.sx > 15)
        & (a.sy > 5)
        & (a.alt < 0.4)
        & (a.split_dx < 0.65)
        & a.gradient.between(0.035, 0.22)
        & (a.valid >= 18)
        & (abs(xc) < 5.5)
        & (abs(yc) < 12)
        & np.isfinite(a.xm + a.ym)
    )
    a["train"] = a.quality & ~a.test & a.mag.between(15.5, 19.5)
    return a


def fit_edges(edges, *, calibrated=False):
    """Fit already selected blue-edge centroids. fx and fy are FPA equivalent pixels."""
    a = edges.reset_index(drop=True)
    if len(a) < 6 or a.sca.nunique() < 2:
        raise ValueError("Require at least six good edges across two or more detectors")
    if "exp" in a and a.exp.nunique() != 1:
        raise ValueError("Expected one exposure")
    fx, fy = a.fx.values, a.fy.values
    sky = np.column_stack((fx, fy))
    measured = a[["xm", "ym"]].to_numpy(float)
    if calibrated:
        from .grism import _calibration

        # Static biases describe the edge measurement only. Never shift spectra by them.
        biases = _calibration()["edge_bias_px"]
        measured = measured - np.array([biases[str(sca_id(n))] for n in a.sca])
    if not np.isfinite(sky + measured).all() or np.linalg.norm(np.ptp(sky, axis=0)) < 100:
        raise ValueError("Invalid positions or insufficient spatial leverage for rotation")

    def forward(uv):
        out = np.empty_like(measured)
        for n, j in a.groupby("sca").indices.items():
            n = sca_id(n)
            x, y = projection(n, *uv[j].T, [EDGES[n]])
            out[j] = np.column_stack([x[:, 0], y[:, 0]])
        if not np.isfinite(out).all():
            raise ValueError("Edge prediction outside optical domain")
        return out

    raw = forward(sky)
    J = np.stack([forward(sky + d) - raw for d in np.eye(2)], axis=2)
    start = np.median(np.linalg.solve(J, (measured - raw)[:, :, None])[:, :, 0], axis=0)
    params = np.r_[start, 0.0]

    def rotated(p):
        return np.column_stack(Registration(*p).apply(fx, fy))

    def approx(p):
        return raw + np.einsum("ijk,ik->ij", J, rotated(p) - sky)

    offset = 0.0
    for _ in range(2):
        for scale in [[0.45, 0.85], [0.20, 0.55]]:
            result = least_squares(
                lambda p, offset=offset, scale=scale: (
                    (measured - approx(p) - offset) / scale
                ).ravel(),
                params,
                loss="soft_l1",
                x_scale="jac",
                ftol=1e-10,
            )
            if not result.success or np.linalg.matrix_rank(result.jac) < 3:
                raise ValueError("Registration did not converge")
            params = result.x
        delta = forward(rotated(params)) - approx(params)
        error = np.max(abs(delta - offset))
        offset = delta
    if error > 0.001:
        raise ValueError("Large projection linearization error")
    return Registration(*map(float, params))


def register_exposure(paths, stars, *, calibrated=False):
    """paths maps SCA number to ASDF. stars is a preselected point-source DataFrame."""
    stamps = []
    groups = []
    observed = set()
    stars = stars.copy()
    if "test" not in stars:
        stars["test"] = False
    if not pd.api.types.is_bool_dtype(stars.test) or stars.test.isna().any():
        raise ValueError("test must be boolean")
    if "eligible" in stars:
        stars = stars[stars.eligible.eq(True)]
    if "nn" in stars:
        stars = stars[stars.nn > 12]
    stars = stars[stars.mag < 19.5]
    if stars.duplicated(["sca", "ID"]).any():
        raise ValueError("Duplicate star on a detector")
    for n, h in stars.groupby("sca"):
        with open_l2(paths[sca_id(n)]) as det:
            if det.sca != n:
                raise ValueError("SCA and ASDF disagree")
            observed.add(det.exposure)
            if len(observed) > 1:
                raise ValueError("Mixed exposure times")
            a, d = cutouts(det, h)
            if len(a):
                stamps.append(d)
                groups.append(a)
    if not groups:
        raise ValueError("No usable blue-edge windows")
    a = pd.concat(groups, ignore_index=True)
    if not ((~a.test) & (a.mag > 15.5) & (a.mag < 18.5)).any():
        raise ValueError("No stars in the stacking magnitude range")
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        a = measure(a, np.concatenate(stamps))
    reg = fit_edges(a[a.train], calibrated=calibrated)
    return reg, a
