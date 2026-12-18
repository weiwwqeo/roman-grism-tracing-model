# Calibrated GRISM +1 wavelengths

[Offline notebook](../notebooks/wavelength.ipynb) · [Coefficients](../src/roman_trace/data/pfac.json) · [Python implementation](../src/roman_trace/grism.py)

Use `Grism` for the point-source wavelength calibration and matching cross-dispersion geometry. The package also keeps `TraceModel` and the module-level `get_trace` for projects that require the native wavelength convention. Run each extraction with a single convention. Existing fitted pointings for the native convention should be refitted from the original blue-edge measurements.

## Pipeline use

For an exposure in the retained Dataset O PFAC sample, use the bundled pointing.

```python
import numpy as np
from roman_trace import Grism, wavelength_offset_nm

model = Grism.exposure("G28")
x0, y0 = 3984.1632759633258, 2862.951656439302
dx, dy, wave = model.get_trace(x0, y0, "WFI07", rows=[2300, 2600, 2900])
np.testing.assert_allclose(wave, [1.072476984, 1.399865202, 1.728049667])
# Inspect the correction in nm. It is already included in wave.
print(wavelength_offset_nm(7, x0, y0))
```

Inputs are zero-based direct positions in the receiving detector's L2 GWCS. Wavelengths are vacuum µm. With no sampling argument, the model samples integer detector rows. Specify `rows=` for absolute row numbers or `wavelength=` for a shared calibrated grid. Scalar positions give 1D arrays. Pass arrays of positions on one detector to obtain padded 2D results. Retain the detector bounds and finite-sample checks from the [pixel guide](../README.md#pipeline-input-in-detector-pixels).

For another exposure, install the L2 extra and fit its pointing once using isolated, well-centred multiband reference stars. Use the same [input tables](../README.md#register-a-new-exposure) as for native traces.

```python
from roman_trace import Grism, open_l2
from roman_trace.registration import register_exposure

registration, edges = register_exposure(paths, stars, calibrated=True)
registration.write("pointing.json")
model = Grism(registration)
with open_l2(paths[7]) as det:
    dx, dy, wave = det.get_trace_radec(model, ra, dec)
```

With a table of selected centroids use `fit_edges(edges, calibrated=True)`. Reload saved pointings with `Grism(Registration.read("pointing.json"))` after importing `Registration` from `roman_trace`. The three-number pointing file carries no exposure or mode identifier. Keep both in your reduction metadata. On the command line use the flag on both commands.

```bash
roman-trace register manifest.csv stars.csv --calibrated -o pointing.json
roman-trace predict wfi07.asdf sources.csv pointing.json --calibrated -o traces.csv
```

For a common calibrated extraction grid, project **calibrated bin edges** to detector pixels before extracting. Save the same calibrated bin centres. For row-based extraction, propagate the returned wavelengths before coaddition. **Do not add another 1.05 nm, detector plane or redshift alignment to those wavelengths.** At a fixed row the calibrated and native conventions also differ slightly in cross-dispersion geometry and pointing. Reproject archived spectra if those changed.

## How the calibration works

One exposure has one focal-plane shift and rotation. The registration solver removes fixed detector biases from measured blue edges before fitting the rigid motion. These biases are confined to astrometry. The saved PFAC pointings cover 36 exposures. G01, G06, G11, G16, G21, G26, G31, G36 and G41 were excluded from training and have no bundled calibrated pointing.

The additive correction in nm for detector i is

```text
delta = 1.05 + a[i] + b[i] (x - 2044)/2044 + c[i] (y - 2044)/2044
lambda_calibrated_um = lambda_native_um + delta / 1000
```

The three coefficients are stored in `planes_nm[i-1]`. WFI18 already includes its additional −0.450078 nm term. At a requested calibrated wavelength, the forward model subtracts the correction before evaluating GDPS. Row inversion returns calibrated labels. The `baseline=True` diagnostic uses the native GDPS wavelength convention.

The spatial term applies where both direct coordinates lie in [0, 4087]. Outside this region only the global zero point applies. An off-chip source can still have a visible spectrum. For extended-source morphology derivatives, pass the fixed central direct position as `wavelength_xy` to `Grism.predict` while varying `direct_xy`. This prevents a change of wavelength reference at a chip boundary.

The science interval is **1.065–1.835 µm**. Row inversion returns NaN beyond coverage. For rendering backgrounds, `Grism(registration, extended=True)` permits explicit sampling from 0.99 to 1.93 µm. The extra range is unvalidated. The solution applies to order +1 only.

## PFAC validation

![Wavelength residuals for 68 held-out DESI stars](images/wavelength.png)

A set of 83 DESI stars anchors the global zero point. Repeated observations of 589 multiband point sources constrain detector planes after removing per-star, per-band offsets. Seven anchor stars on WFI18 constrain the additional local term. Calibration uses stellar absorption spectra and excludes extended sources and emission-line galaxy anchors.

We held the registration fixed and compared 68 additional DESI stars on common valid wavelength bins across 1,583 single-exposure records. Each coadd was matched to a vacuum BOSZ template using its DESI stellar velocity. Positive residuals denote an additional shift toward longer wavelengths.

| Wavelength terms | Median absolute error (nm) | Mean absolute error (nm) | P90 (nm) |
|---|---:|---:|---:|
| Native axis | 0.971 | 0.955 | 1.375 |
| Global zero point | 0.203 | 0.296 | 0.615 |
| Global and detector planes | 0.170 | 0.230 | 0.557 |
| Full solution including WFI18 | 0.156 | 0.218 | 0.557 |

The full solution reduced mean absolute error by 0.077 nm relative to the global zero point alone. The paired 95% bootstrap interval across stars is 0.043–0.113 nm. This comparison measures whole-spectrum shifts in the calibration field. Individual line centroids, extended sources and other fields require separate checks. The interval excludes common template systematics.
