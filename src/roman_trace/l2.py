"""Roman WFI_CEN L2 adapter. ASDF is needed only for opening files."""

from contextlib import contextmanager

import numpy as np

from .model import WAVE, sca_id, sky_to_fpa, vectors


def _on_detector(x, y, samples):
    """Keep in-frame centres in sampling order, padding shorter traces on the right."""
    keep = (0 <= x) & (x < 4088) & (0 <= y) & (y < 4088)
    counts = keep.sum(axis=1)
    slots = np.arange(counts.max()) < counts[:, None]
    result = []
    for values in samples:
        out = np.full(slots.shape, np.nan)
        out[slots] = values[keep]
        result.append(out)
    return tuple(result)


class Detector:
    def __init__(self, roman):
        self.roman = roman
        m = roman["meta"]
        p = m["pointing"]
        if (
            p["target_aperture"] != "WFI_CEN"
            or m["instrument"]["optical_element"] != "GRISM"
        ):
            raise ValueError("Expected WFI_CEN GRISM L2")
        self.sca = sca_id(m["instrument"]["detector"][-2:])
        self.wcs = m["wcs"]
        self.pointing = (
            p["target_ra"],
            p["target_dec"],
            p["pa_aperture"],
            m["velocity_aberration"]["scale_factor"],
        )
        self.exposure = str(m["exposure"]["start_time"])

    def field(self, x, y):
        ra, dec = self.wcs(*vectors(x, y), with_bounding_box=False)
        return sky_to_fpa(ra, dec, *self.pointing)

    def predict(self, model, x, y, wavelength=WAVE, *, baseline=False):
        """x,y are native undispersed positions, possibly outside the detector."""
        return model.predict(
            *self.field(x, y), self.sca, wavelength, direct_xy=(x, y), baseline=baseline
        )

    def get_trace(self, model, x, y, *, wavelength=None, rows=None):
        """As TraceModel.get_trace, using this L2 GWCS and detector number."""
        return model._offsets(x, y, self.sca, self.field(x, y), wavelength, rows)

    def get_trace_radec(
        self,
        model,
        ra,
        dec,
        *,
        on_detector=True,
        absolute=False,
        wavelength=None,
        rows=None,
    ):
        """Predict GRISM +1 from unregistered catalogue RA and Dec in degrees.

        Returns (dxs, dys, wavs) in pixels and µm. Offsets are relative to the
        undispersed position in this L2 GWCS. Set absolute=True for (x, y, wavs).
        Sampling follows get_trace. By default only centres on this detector
        survive. Set on_detector=False to preserve the original sampling grid.

        Scalar inputs yield 1D arrays, empty for no overlap. For a batch, source
        order is preserved and shorter traces are padded on the right with NaN.
        """
        single = np.ndim(ra) == np.ndim(dec) == 0
        ra, dec = vectors(ra, dec)
        if np.any(np.abs(dec) > 90):
            raise ValueError("Declination must be between -90 and 90 degrees")
        # Off-chip direct positions can disperse onto this or several SCAs.
        x0, y0 = vectors(*self.wcs.invert(ra, dec, with_bounding_box=False))
        dx, dy, w = self.get_trace(model, x0, y0, wavelength=wavelength, rows=rows)
        x, y = x0[:, None] + dx, y0[:, None] + dy
        result = (x, y, w) if absolute else (dx, dy, w)
        if on_detector:
            result = _on_detector(x, y, result)
        return tuple(a[0] for a in result) if single else result

    def at_rows(self, model, x, y, rows, *, baseline=False):
        return model.at_rows(
            *self.field(x, y), self.sca, rows, direct_xy=(x, y), baseline=baseline
        )


@contextmanager
def open_l2(path):
    import asdf

    with asdf.open(path, lazy_load=True) as tree:
        yield Detector(tree["roman"])
