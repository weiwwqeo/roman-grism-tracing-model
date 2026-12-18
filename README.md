# Roman Grism Trace

Predict the **Roman WFI GRISM** trace on any of the 18 detectors. This version combines the SSC GDPS optical model with a fixed correction per detector. Measure one blue-edge shift and rotation per exposure, then predict traces from direct-image positions, including sources with no detectable continuum.

[Run the notebook](notebooks/roman_grism_trace.ipynb) · [Calibration and validation](docs/calibration.md) · [中文指南](docs/README.zh-CN.md) · [Upstream optical model](https://github.com/RomanSpaceTelescope/GDPS_optical_model)

![G01 source positions and v9 predictions in WFI focal-plane order](docs/images/G01-traces.png)

*G01 · 1,264 spectra on 18 detectors. Squares mark multiband direct positions, coloured by detector x. Black curves magnify only the deviation from each best-fit straight line by 50×.*

[Download the 19-page detector atlas](docs/G01-v9-atlas.pdf) · [Explore a detector in the notebook](notebooks/roman_grism_trace.ipynb)

This is an independent research implementation. For official GRISM and PRISM models, see [RomanSpaceTelescope/GDPS_optical_model](https://github.com/RomanSpaceTelescope/GDPS_optical_model). The single-detector interface covers **order +1, width 1**. The exposure interface also projects +2 for contamination studies. It provides detector coordinates and wavelength, with no spectral extraction or flux calibration.

## Project a catalogue across detector gaps

Supply one exposure's L2 files and unshifted catalogue sky coordinates in degrees. A direct position in a gap can produce multiple trace segments. Use each segment on its receiving detector.

```python
from roman_trace import ExposureProjector

with ExposureProjector(paths, "G28") as projector:
    traces = projector.project(149867, 265.44319576631193, 73.17316977279923)

first = traces[149867, 1]
for segment in first.segments:
    print(segment.sca, segment.wavs[[0, -1]], segment.mode)
# WFI09 and WFI08. first.covered is False in the gap.
```

![G28 source 149867 has a first-order trace on WFI09 and WFI08 with no data in the detector gap.](docs/images/G28-cross-detector.png)

*The undispersed position of source 149867 falls in the gap. The teal prediction follows the bright first-order spectrum on both detectors. The grey interval has no data in this exposure. Each L2 cutout uses its own column origin and brightness scale.*

[Projection API](docs/multi_detector.md) · [G28 example](examples/multi_detector.py)

### Second-order blue end

![G30 WFI04 source 92793. The corrected second-order trace follows the five L2 profile peaks below the registered GDPS prediction.](docs/images/G30-order2-blue.png)

*G30 was held out of the +2 fit. For source 92793 on WFI04, the bright ridge shifts from about 9 to 3 pixels below the registered GDPS prediction (orange). The teal curve follows the measured peaks (circles).*

The experimental correction changes only the +2 column position over 0.990–1.150 µm where supported. The horizontal axis uses GDPS wavelength labels. Only +1 has an independently calibrated wavelength axis. [Reproduce both figures](docs/multi_detector.md#reproduce-the-l2-figures).

## Calibrated wavelengths for science extraction

Use `Grism` for stellar wavelength calibration and the matching geometry. [Pipeline guide and validation](docs/wavelength.md) · [Run the offline example](notebooks/wavelength.ipynb)

```python
from roman_trace import Grism

model = Grism.exposure("G28")  # Dataset O PFAC only
dxs, dys, wavs = model.get_trace(3984.1632759633258, 2862.951656439302, "WFI07")
```

`wavs` already includes the global zero point and detector correction in vacuum µm. For a new exposure, run `register_exposure(paths, stars, calibrated=True)` and pass the resulting registration to `Grism`. The CLI takes `--calibrated` on both `register` and `predict`. On 68 held-out DESI stars the median absolute whole-spectrum residual was **0.156 nm**. Validation covers 1.065–1.835 µm in PFAC.

The following `TraceModel` and standalone `get_trace` examples retain the native wavelength convention for compatibility. Their example pointing files belong to that convention.

## Install

Use Python 3.10 or later. Start in the repository root with a fresh environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[demo]"
jupyter lab notebooks/roman_grism_trace.ipynb
```

For prediction alone, use `python -m pip install .`. For Roman L2 ASDF input, use `python -m pip install ".[l2]"`. The model coefficients and reference configuration travel with the wheel. The [worked example](notebooks/roman_grism_trace.ipynb) runs offline after installation and uses only the small files in this checkout.

## Pipeline input in detector pixels

For `get_trace`, supply the **zero-based undispersed** position projected onto the target L2 detector. The detector can be `7` or `"WFI07"`. This example uses G28 source #33580.

```python
import numpy as np
from roman_trace import get_trace, Registration, TraceModel

x0, y0 = 3984.1632759633258, 2862.951656439302
reg = Registration.read("examples/G28.json")  # G28 only
dxs, dys, wavs = get_trace(x0, y0, detector=7, registration=reg)
xt, yt = x0 + dxs, y0 + dys
on_chip = (xt >= 0) & (xt < 4088) & (yt >= 0) & (yt < 4088)
cols, rows = xt[on_chip], np.rint(yt[on_chip]).astype(int)
print(len(rows), rows[0], rows[-1])  # 705 2295 2999
```

- `dxs, dys` are offsets from the supplied position in pixels. `wavs` gives the corresponding wavelengths in µm. The default samples each integer y row in 1.065–1.835 µm. Retain the fractional x centre for extraction.
- `get_trace(x0, y0, 7)` gives nominal geometry without exposure alignment. For science, fit [one registration per exposure](#register-a-new-exposure) and pass it once. Leave the input coordinates unshifted.
- For catalogues reuse `model = TraceModel(reg)` and call `model.get_trace(x0, y0, 7)` with 1D arrays from one detector at a time. Scalar inputs return three 1D arrays. Batch outputs have shape `(N, M)` with NaN padding for shorter traces. Keep off-chip sources until you check where their spectra fall.
- Use `wavelength=[1.1, 1.5, 1.8]` for a shared wavelength grid or `rows=[2300, 2600, 2900]` for absolute detector rows. Both use the full 0.985–1.94 µm model domain. Rows outside the model return NaN. Only 1.065–1.835 µm has been validated.

The bundled `pixel_to_fpa` mapping approximates Dataset O's WFI_CEN GWCS. Across 222,434 positions in 45 exposures, the P90 absolute difference in x from using the original field angles at matched rows was 0.000013 px (maximum 0.00173 px). This compares two interfaces to the same model. For the exposure's own GWCS use `detector.get_trace` with [an open L2 file](#register-a-new-exposure).

## Exposure registration file

`pointing.json` is the output of [`roman-trace register`](#register-a-new-exposure). It stores the rigid motion fitted to bright stars' blue edges. All 18 detectors share one solution per exposure. The filename is arbitrary. The file has no exposure ID, so keep it associated with its exposure.

Here is the complete [G28 example](examples/G28.json). [G01](examples/G01.json) has its own solution. Supply exactly three finite numbers.

```json
{
  "dx_fpa": -4.009388261025593,
  "dy_fpa": -5.190250485942663,
  "theta_rad": -9.752671036948056e-06
}
```

1. `theta_rad` rotates the focal plane about WFI_CEN in radians. A positive angle rotates the +x axis toward +y.
2. `dx_fpa` and `dy_fpa` then shift along the focal-plane x and y axes in equivalent pixels (0.11 arcsec per pixel). Detector axes can differ. Leave catalogue positions unchanged and let the model apply this correction once.

```python
from roman_trace import Registration, TraceModel

reg = Registration.read("examples/G28.json")  # G28 only
model = TraceModel(reg)
```

To save a Python fit from `register_exposure` or `fit_edges`, call `reg.write("pointing.json")`. The [notebook](notebooks/roman_grism_trace.ipynb) reproduces G28 from the bundled blue-edge measurements.

## From sky coordinates to visible spectra

With the `l2` extra, `get_trace_radec` accepts catalogue RA and Dec in degrees. Use the best available multiband centroids. The L2 file selects the **detector receiving the light**. Its GWCS is evaluated beyond the detector boundary, so a source in a chip gap can contribute to both adjacent detectors. The model applies the exposure registration once.

```python
from roman_trace import Registration, TraceModel, open_l2

model = TraceModel(Registration.read("pointing.json"))
with open_l2("wfi17_grism_cal.asdf") as detector:
    dxs, dys, wavs = detector.get_trace_radec(model, ra, dec)
    # For direct use on an image, request zero-based column and row instead.
    x, y, wavs = detector.get_trace_radec(model, ra, dec, absolute=True)
```

- Offsets refer to the undispersed position returned by `detector.wcs.invert(ra, dec, with_bounding_box=False)`. Wavelengths are in µm. Default sampling follows `get_trace`.
- `on_detector=True` keeps only centres with both coordinates in `[0, 4088)`. Check aperture edges, bad pixels and other extraction masks separately. Pass `on_detector=False` to keep off-chip samples or preserve a shared `wavelength=` or `rows=` grid.
- A single source with no overlap returns three empty arrays. A batch preserves input order and pads each shorter spectrum on the right with NaN. Use `np.isfinite(wavs[i])` per source. If none overlap, all shapes are `(N, 0)`.

**Example across a chip gap.** For G01 source #155025, use `examples/G01.json` and the same catalogue position (263.0276555635°, 73.1772312532°) on each G01 L2. WFI18 receives 216 rows at 1.066–1.291 µm and WFI17 receives 200 rows at 1.627–1.835 µm. Keep these segments separate across the unobserved interval.

## Predict a trace from field angles

The example uses source #33580 on WFI07. The saved registration belongs to G28 only. Supply the unregistered field position and choose the detector on which you want the spectrum.

```python
import numpy as np
from roman_trace import Registration, TraceModel

model = TraceModel(Registration.read("examples/G28.json"))
u, v = -0.39736936872085904, 0.1533545232353579
wave = np.linspace(1.065, 1.835, 101)

beam = model.get_beam_trace(
    xref_fpa=u, yref_fpa=v, sca=7, order="1", width=1, wavelength=wave
)[0]
x, y = beam["trace_sca_x"][0], beam["trace_sca_y"][0]
on_chip = (x >= 0) & (x < 4088) & (y >= 0) & (y < 4088)
print(np.column_stack([beam["trace_wvl"][0], x, y])[on_chip][:3])
```

The GDPS-style method returns a list of dictionaries, one per input source. Each trace array has shape `(1, M)`. For a batch of N sources at M wavelengths use `model.predict(u, v, sca, wave)` to get x and y arrays of shape `(N, M)`.

### Compare with measured detector rows

```python
xy = (3984.1632759633258, 2862.951656439302)
rows = [2293, 2644, 2996]
x_v9, wavelength = model.at_rows(u, v, 7, rows, direct_xy=xy)
x_gdps, _ = model.at_rows(u, v, 7, rows, baseline=True)
print(np.column_stack([rows, wavelength[0], x_gdps[0], x_v9[0]]))
```

Both predictions use the same registration. The baseline uses the pinned GDPS configuration. The v9 correction changes x at fixed y and preserves the underlying wavelength mapping. Rows outside the model grid return NaN. Check detector bounds separately.

![Native G28 L2 cutout, predicted centre lines and measured residuals](docs/images/trace-overlay.png)

*The bright ridge follows the teal line. White circles are independently measured L2 centres. This held-out star was selected for a large improvement. Its median absolute x residual falls from 0.641 to 0.038 px across 15 rows. The population results below give a better estimate of typical accuracy.*

## Trace geometry across the field

![WFI03 source positions, measured and predicted offsets, and the field intercept](docs/images/G01-WFI03.png)

**WFI03 · G01.** The left panel uses the same 50× curvature display as the overview. In the middle panel, lines show v9 predictions and dots mark 923 measured L2 centres for 76 sources. Both axes use native pixels. On the right, the background shows the predicted cross-dispersion offset at y = y₀. Each outlined square estimates this intercept by adding that spectrum's median measured residual to the v9 intercept.

G01 was excluded from the detector and FPA fits. The atlas uses G01's own blue-edge registration and shows geometry, including some registration stars. It is separate from the held-out validation below. In [section 5 of the notebook](notebooks/roman_grism_trace.ipynb), set `detector_id` to 1–18 and `magnification` to 1 for physical scale. Run `python notebooks/trace_atlas.py` with the demo extra to rebuild both figures and the PDF.

### On a native L2 exposure

![G28 WFI focal plane with 490 v9 traces in cyan and source positions in gold](docs/images/focal-plane.png)

*Dataset O, exposure G28. Gold circles mark direct positions and cyan curves show the first-order prediction from 1.065 to 1.835 µm. The L2 backdrop is reduced by a factor of four for display. The overview includes reference stars.*

## Coordinate conventions

| Quantity | Convention |
|---|---|
| `xref_fpa`, `yref_fpa` | Field angles in **degrees** relative to WFI_CEN before exposure registration |
| `sca` | Integer 1–18. A source outside a detector may still disperse onto it |
| `direct_xy` | Optional zero-based undispersed position in the target L2 GWCS, in pixels. Supplying this bypasses the approximate FPA-to-direct mapping |
| `trace_sca_x`, `trace_sca_y` | Detector column and row in native pixels. Dispersion runs approximately along y |
| `wavelength`, `trace_wvl` | Micrometres. The default grid has 15 samples from 1.065 to 1.835 µm |
| `dx_fpa`, `dy_fpa`, `theta_rad` | Rotate about WFI_CEN in radians, then translate in 0.11 arcsec equivalent pixels |

For sky coordinates use `sky_to_fpa(ra, dec, pointing_ra, pointing_dec, pointing_pa, va_scale_factor)` from `roman_trace`. Supply all angles in degrees, the WFI_CEN pointing and the exposure's velocity-aberration factor. Apply the registration once, inside the model.

## Register a new exposure

Install the L2 extra. Prepare one exposure at a time. The L2 adapter requires WFI_CEN and GRISM.

| Input | Required CSV columns |
|---|---|
| `files.csv` | `sca,file` for each detector. ASDF paths can be relative to this CSV |
| `stars.csv` | `sca,ID,x,y,mag` for isolated, stable multiband point sources with reliable centres |
| `sources.csv` | `ID,x,y` for the science targets, optionally `sca` |

Use undispersed positions projected onto each target detector. For registration, mag is the brightest 0.4 arcsec aperture AB magnitude across F106, F129, F158 and F184. The initial stack uses 15.5 < mag < 18.5. The solver selects quality edges with 15.5 ≤ mag < 19.5. Optional columns `test`, `eligible` and `nn` exclude held-out references, ineligible stars and neighbors within 12 pixels. Aim for broad focal-plane coverage. Check `train` in the output diagnostics.

```bash
roman-trace register files.csv stars.csv -o pointing.json --diagnostics edges.csv
roman-trace predict wfi07_grism_cal.asdf sources.csv pointing.json -o traces.csv --samples 101
```

Reuse this registration for every detector of this exposure. In Python, the same workflow is available through `roman_trace.registration.register_exposure` and `open_l2`. For premeasured reference edges the notebook shows how to call `fit_edges`.

```python
from roman_trace import Registration, TraceModel, open_l2

with open_l2("wfi07_grism_cal.asdf") as detector:
    model = TraceModel(Registration.read("pointing.json"))
    dxs, dys, wavs = detector.get_trace(model, 3984.16, 2862.95)
```

## How does v9 compare with GDPS?

Both models use the same blue-edge registration. The baseline uses the official GDPS optical model. Roman Grism Trace v9 adds the detector correction. Each of nine folds withholds one pointing block from the detector fit. The comparison uses the **same 181,598 positions from 781 held-out stars** in 36 exposures. Errors are absolute cross-dispersion residuals in pixels at fixed detector row.

| Model | Median | P90 | Above 0.5 px |
|---|---:|---:|---:|
| GDPS + blue edges | 0.15140 | 0.37906 | 4.087% |
| **v9** | **0.04313** | **0.13732** | **0.474%** |

Across the retained exposures, v9 lowered P90 by **63.8%** relative to GDPS with blue-edge registration. P90 decreased on all 18 detectors and in all nine pointing blocks. These same-field results do not establish absolute wavelength accuracy or performance in other fields.

**Exposure quality matters.** In Dataset O, the nine block-opening exposures were excluded from both calibration fits. On these exposures v9 reaches a P90 of 0.280 px. Bright spectra in G06, G21, G36 and G41 can be asymmetric or split. A fixed centre-line prediction cannot undo that profile distortion. See the [exposure audit](docs/exposure_audit.csv), [per-detector and exposure statistics](docs/metrics.csv) and [calibration notes](docs/calibration.md).

![Validation across 45 exposures and 18 detectors](docs/images/validation.png)

## Acknowledgments

We used OpenAI Codex to help implement the detector corrections and pipeline interfaces, analyse trace residuals, and write and run tests. Codex also helped prepare the figures, documentation and example notebook.

## License, reference files and checks

The project uses the [MIT License](LICENSE). See the separate notices below for upstream materials.

The [SSC optical configuration](src/roman_trace/data/upstream.json) is pinned to [commit 7a5de6c](https://github.com/RomanSpaceTelescope/GDPS_optical_model/tree/7a5de6cacdc901854ad1e4aa601d0d63d72af7ee) of GDPS Optical Model. The [nominal edge table](src/roman_trace/data/WFI_grism_edge_wavelengths.ecsv) is bundled separately. See [third-party notices](THIRD_PARTY_NOTICES.md) for provenance and license terms. The [v9 coefficients](src/roman_trace/data/v9.json) are specific to this configuration.

Run `python -m unittest discover -s tests -v` after installation. The [standalone quickstart](examples/quickstart.py) uses G01 to illustrate a direct source outside the chip. Its saved registration is for prediction only.
