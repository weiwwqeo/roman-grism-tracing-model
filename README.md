# Roman Grism Trace

Predict the **Roman WFI GRISM +1 centre line** on any of the 18 detectors. Version 9 combines the SSC GDPS optical model with a fixed correction per detector. Measure one blue-edge shift and rotation per exposure, then predict traces from direct-image positions, including sources with no detectable continuum.

[Run the notebook](notebooks/roman_grism_trace.ipynb) · [Calibration and validation](docs/calibration.md) · [中文指南](docs/README.zh-CN.md) · [Upstream optical model](https://github.com/RomanSpaceTelescope/GDPS_optical_model)

![G01 source positions and v9 predictions in WFI focal-plane order](docs/images/G01-traces.png)

*G01 · 1,264 spectra on 18 detectors. Squares mark multiband direct positions, coloured by detector x. Black curves magnify only the deviation from each best-fit straight line by 50×.*

[Download the 19-page detector atlas](docs/G01-v9-atlas.pdf) · [Explore a detector in the notebook](notebooks/roman_grism_trace.ipynb)

This is an independent research implementation. For official GRISM and PRISM models, see [RomanSpaceTelescope/GDPS_optical_model](https://github.com/RomanSpaceTelescope/GDPS_optical_model). The interface here covers **order +1, width 1**. It provides detector coordinates and wavelength, with no spectral extraction or flux calibration.

## Install

Use Python 3.10 or later. Start in the repository root with a fresh environment. Earlier versions of this project also import as `roman_trace`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[demo]"
jupyter lab notebooks/roman_grism_trace.ipynb
```

For prediction alone, use `python -m pip install .`. For Roman L2 ASDF input, use `python -m pip install ".[l2]"`. The model coefficients and reference configuration travel with the wheel. The [worked example](notebooks/roman_grism_trace.ipynb) runs offline after installation and uses only the small files in this checkout.

## Predict a trace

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
    x, y = detector.predict(model, 3984.16, 2862.95)
```

## How accurate is v9?

Each of nine folds withholds one pointing block from the detector fit. The comparison uses the **same 181,598 positions from 781 held-out stars** in 36 exposures. Errors are absolute cross-dispersion residuals in pixels at fixed detector row.

| Model | Median | P90 | Above 0.5 px |
|---|---:|---:|---:|
| GDPS + blue edges | 0.15140 | 0.37906 | 4.087% |
| v8 | 0.04469 | 0.13969 | 0.479% |
| v8 with the v9 exposure mask | 0.04477 | 0.13964 | 0.480% |
| **v9** | **0.04313** | **0.13732** | **0.474%** |

P90 improved relative to v8 in all nine pointing blocks and on 17 of 18 detectors. WFI02 increased from 0.12084 to 0.12157 px. These same-field results do not establish absolute wavelength accuracy or performance in other fields.

**Exposure quality matters.** In Dataset O, the nine block-opening exposures were excluded from both calibration fits. On these exposures v9 reaches a P90 of 0.280 px. Bright spectra in G06, G21, G36 and G41 can be asymmetric or split. A fixed centre-line prediction cannot undo that profile distortion. See the [exposure audit](docs/exposure_audit.csv), [per-detector and exposure statistics](docs/metrics.csv) and [calibration notes](docs/calibration.md).

![Validation across 45 exposures and 18 detectors](docs/images/validation.png)

## License, reference files and checks

The project uses the [MIT License](LICENSE). See the separate notices below for upstream materials.

The [SSC optical configuration](src/roman_trace/data/upstream.json) is pinned to [commit 7a5de6c](https://github.com/RomanSpaceTelescope/GDPS_optical_model/tree/7a5de6cacdc901854ad1e4aa601d0d63d72af7ee) of GDPS Optical Model. The [nominal edge table](src/roman_trace/data/WFI_grism_edge_wavelengths.ecsv) is bundled separately. See [third-party notices](THIRD_PARTY_NOTICES.md) for provenance and license terms. The [v9 coefficients](src/roman_trace/data/v9.json) are specific to this configuration.

Run `python -m unittest discover -s tests -v` after installation. The [standalone quickstart](examples/quickstart.py) uses G01 to illustrate a direct source outside the chip. Its saved registration is for prediction only.
