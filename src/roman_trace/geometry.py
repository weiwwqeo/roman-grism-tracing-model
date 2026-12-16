"""Fixed detector correction in native L2 pixel coordinates."""

import numpy as np
from numpy.polynomial.legendre import legvander


def field_terms(x, y):
    """Triangular Legendre basis ordered by total degree, then increasing x degree."""
    u, v = [legvander((np.asarray(z, float) - 2044) / 2044, 4) for z in (x, y)]
    return np.stack(
        [u[..., j] * v[..., d - j] for d in range(5) for j in range(d + 1)], axis=-1
    )


def design(x, y, row):
    p = field_terms(x, y)
    l = legvander((np.asarray(row) - np.asarray(y)) / 500, 2)
    return (l[:, :, None] * p[:, None, :]).reshape(-1, 45)


def correction(beta, x, y, rows):
    """Compute x correction for N objects and N by M rows without expanding N×M×45."""
    coeff = field_terms(x, y) @ np.asarray(beta).reshape(3, 15).T
    z = (rows - np.asarray(y)[:, None]) / 500
    return (
        coeff[:, 0, None] + coeff[:, 1, None] * z + coeff[:, 2, None] * (1.5 * z * z - 0.5)
    )
