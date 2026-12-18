# Catalogue projection for a single Roman WFI exposure

Install the L2 extra. Load one exposure at a time. Pass the entire relevant sky catalogue, including sources outside the direct detector footprints. The calibration star quality cuts apply to fitting the model. Science targets and contamination parents may include galaxies.

```python
from roman_trace import ExposureProjector

with ExposureProjector(paths, "G28") as projector:
    traces = projector.project(ids, ra_deg, dec_deg)

for (source_id, order), trace in traces.items():
    for part in trace.segments:
        # Use fractional columns and rows on the receiving detector.
        x, y, wave = part.x, part.y, part.wavs
        sl = slice(part.start, part.stop)
        assert (wave == trace.grid[sl]).all()
        print(part.exposure, source_id, order, part.sca, part.mode, sl)
    # Internal gaps are half-open ranges of indices on this order's grid.
    missing = [trace.grid[i:j] for i, j in trace.gaps]
```

[Run the G28 example](../examples/multi_detector.py) with 18 L2 paths in any order. ID 149867 has a +1 segment on WFI09 and another on WFI08. Its undispersed position is outside both. ID 194007 has +2 segments on WFI06 and WFI05. ID 106750 has a +2 segment on WFI04 even though its +1 has no coverage.

## Inputs

- `paths` contains one GRISM WFI_CEN L2 file per detector in a single exposure. By default all 18 are required. Set `allow_partial=True` for a subset. Then coverage refers only to the supplied files. Exposure start times must match. Duplicate SCAs raise an error.
- The second argument is the exposure label. With no `model`, a saved PFAC registration and its expected L2 start time are selected for the 36 retained exposures. For a different registration, pass `model=Grism(registration)` explicitly and associate the label with the correct files. The custom model path checks consistency between files. It cannot verify the association between a registration and the files.
- Supply scalar or equal-length 1D arrays of unique integer or string IDs and unregistered RA and Dec in degrees. Each detector uses its own velocity aberration factor and inverse GWCS. A single shared registration is applied once per prediction. The +2 search bounds the dispersed footprint before any direct-image selection.
- `orders=(1, 2)` by default. Use `orders=(1,)` or `orders=(2,)` for a single order. Grids default to 0.0005 µm spacing over 1.065–1.835 µm and 0.990–1.918 µm respectively. Override either with `wavelengths={1: wave1, 2: wave2}`. Arrays must increase strictly. Supply a Grism with `extended=True` for +1 outside its science interval, up to the 0.990–1.930 µm model limits. Use dense grids to detect narrow intersections.
- `margin=0` keeps only centres in [0, 4088) on both axes. Positive margins up to 512 px include nearby centres for rendering and footprint checks. Use `part.on_detector` to select actual on-chip samples. Check rounded pixel indices and aperture bounds separately.

## Outputs and conventions

Each input ID and order has an `OrderTrace`, even if its segment tuple is empty. Segments are sorted by grid start and receiving SCA. `covered` gives the union of on-chip sample centres on the requested grid. It includes no data-quality, spectral response or signal requirement. The returned `gaps` omit missing samples before the first and after the last covered sample. Edge wavelengths are sampled limits.

Each `TraceSegment` belongs to one SCA and one calibration mode. A mode change can produce consecutive segments on the same SCA without a gap. Preserve the key `(exposure, source_id, order, sca, start)`. Treat contiguous samples only within each segment when interpolating or painting. `x0, y0` are zero-based undispersed coordinates in the receiving SCA. `dxs, dys` are offsets from them. `x, y` are absolute, fractional L2 pixel coordinates. `direct_on_detector` is a diagnostic.

| Mode | Meaning |
|---|---|
| +1 `pfac` | Calibrated vacuum wavelengths and geometry. Off-chip origins use the global wavelength term only. |
| +1 `extended` | Model samples outside the validated interval for scene rendering. |
| +2 `blue` | Registered GDPS with an empirical x correction over 0.990–1.150 µm where supported. |
| +2 `gdps` | Registered optical model only. No historical per-frame shift is applied. |

The experimental +2 surface uses PFAC point sources on 18 SCAs, with a fourth-degree field polynomial and a quadratic dependence on optical wavelength labels. `order2_dx(sca, x0, y0, wavelength)` returns that additive shift in pixels or NaN outside support. It is already included in blue segments. Automatic blue correction is enabled for saved PFAC registrations and disabled for custom models. Override with `blue=True` or `blue=False`. The +2 labels have no independent absolute wavelength calibration. Keep the original risk guard when testing the revised geometry.

## PFAC validation

On the G28 point-source sample, 19 of 793 sources with +1 coverage and 114 of 841 with +2 coverage reached two SCAs. These counts require a span of at least 30 detector rows on each receiving SCA. They describe geometric coverage on the two default grids. A projected segment may be too faint to detect.

For the +2 blue correction, five-fold validation held out source IDs across nine PFAC pointings. We averaged absolute column residuals over the measured bands of each track. The median across 2,266 tracks fell from 3.10 to 0.25 pixels. The 90th percentile remained 6.28 pixels. Among the 1,262 tracks with peaks in at least four of five bands, the corrected median was 0.22 pixels and the 90th percentile was 0.56 pixels. Retain conservative contamination masks for weak or ambiguous spectra.

## Large catalogues

```python
with ExposureProjector(paths, "G28", margin=15, chunk_size=64) as projector:
    for part in projector.iter_segments(ids, ra_deg, dec_deg):
        # Write or render each part on part.sca.
        consume(part)
```

The iterator emits occupied segments in detector order and needs the open context. `chunk_size` controls the number of candidate sources evaluated together on a wavelength grid. For very large catalogues, pass successive source batches to the same open projector. `project` materializes the segments for the entire input. No extraction, flux subtraction, flag updates or coaddition occurs in either method.

## Reproduce the L2 figures

The [plotting script](../examples/plot_trace_cases.py) takes the two G28 L2 files in either order, followed by G30 WFI04. Run from the repository root with the `l2` and `demo` extras installed. Replace the filenames with your local paths.

```bash
python examples/plot_trace_cases.py G28_WFI08.asdf G28_WFI09.asdf G30_WFI04.asdf
```

Both figures mask flagged pixels and subtract each detector row’s median over a 67-column window. The [first-order cutouts](images/G28-cross-detector.png) use a fixed column origin per detector, rounded from the median predicted column. The horizontal axis shows the calibrated wavelength of each native detector row. No pixels are interpolated across the gap.

The [second-order cutout](images/G30-order2-blue.png) follows the registered GDPS centreline. Zero on the vertical axis is the prediction before the blue correction. Circles mark local maxima of the median transverse profiles in five bands with boundaries at 0.990, 1.020, 1.050, 1.080, 1.110 and 1.150 µm. The script refines each peak with a three-point parabola. G30 was excluded from fitting the correction, but the same star was observed in other exposures used for fitting.
