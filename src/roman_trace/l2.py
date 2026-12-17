"""Roman WFI_CEN L2 adapter. ASDF is needed only for opening files."""

from contextlib import contextmanager

from .model import WAVE, sca_id, sky_to_fpa, vectors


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

    def at_rows(self, model, x, y, rows, *, baseline=False):
        return model.at_rows(
            *self.field(x, y), self.sca, rows, direct_xy=(x, y), baseline=baseline
        )


@contextmanager
def open_l2(path):
    import asdf

    with asdf.open(path, lazy_load=True) as tree:
        yield Detector(tree["roman"])
