# How the calibration was measured

For the calibrated wavelength axis and its matching geometry, see [GRISM wavelength calibration](wavelength.md). The diagnostics below describe the native-wavelength TraceModel.


## Geometry

The input is a multiband direct-image position projected into the coordinate system of the target exposure. The GDPS first-order prediction uses the blue-edge translation and rotation for this exposure. At detector row `row`, the additional v9 correction is a sum of Legendre products.

```text
u = (x_direct − 2044) / 2044
v = (y_direct − 2044) / 2044
t = (row − y_direct) / 500

Δx = Σ b[h,d,i] P_h(t) P_i(u) P_(d−i)(v)
x_v9 = x_GDPS+blue + Δx
y_v9 = y_GDPS+blue
```

Each SCA has its own 45 coefficients, serialized with h from 0 to 2, d from 0 to 4, then i from 0 to d. See [geometry.py](../src/roman_trace/geometry.py) and [v9.json](../src/roman_trace/data/v9.json). The correction is additive in detector x. It does not refit wavelength, source position or individual science spectra.

The optional FPA-only path approximates direct coordinates with a separate degree-six mapping learned from 37,784 non-test positions. Prefer the native direct coordinates from the exposure GWCS when available. The field mapping was tested with Dataset O.

## Which measurements entered the fit?

We selected isolated, stable multiband point sources and used centroids measured on native L2 images. We excluded extended sources, unreliable wing centers, single-frame anomalies and windows flagged for possible neighboring spectra. The selection inherits archived candidate and measurement masks from earlier work on the same field. Neither joint deblending centroids nor DUMO images were used to train v9.

We retained exposures two through five of each five-exposure pointing block. Both detector fits and FPA conversion use only these 36 exposures. The [audit table](exposure_audit.csv) records all input counts. Across 18 detectors, the trace fits used 496,466 windows from 2,596 distinct stars.

- G06, G21, G36 and G41 have displaced or split bright profiles and many jump flags. Exposure motion and ramp processing may interact. L2 alone cannot establish the cause.
- G11 and G26 have elevated jump counts after a pointing change. G16 and G31 are also first exposures after large moves. We excluded these four as a precaution.
- G01 has SUSPECT engineering quality across the array.

This mask applies only to Dataset O. A rejected exposure can still receive its own blue-edge registration for diagnostics. Do not copy registrations between exposures.

## Validation

We solved on each detector with six iteratively reweighted least-squares fits. Starting with equal weights, we updated weights after the first five fits to min(1, s / |residual|) using s = 0.32, 0.16, 0.08, 0.04, 0.03 px. On a development subset of 355 training stars, we compared spatial and along-trace orders and robustness settings using median absolute error plus its 90th percentile. The fourth-order spatial, second-order along-trace model scored best. Additional orders were explored after inspecting earlier same-field results. Model comparison here does not establish external generalization.

For the reported errors, the same 783 held-out stars contribute 222,434 windows over 45 exposures. We left out one entire pointing block at a time. Each v9 fold uses 32 exposures for detector geometry. Non-test stars supply the held-out exposure's own blue-edge solution. In the 36 retained exposures, 781 stars contribute 181,598 windows. The official GDPS optical model and Roman Grism Trace v9 use the same measured centroids and blue-edge registration. Repeated measurements of one star are correlated.

[metrics.csv](metrics.csv) gives window-weighted statistics in pixels. Each residual is measured x minus predicted x at fixed row. Median, P90 and P99 use its absolute value. Bias is the signed median. The column gt05 is a fraction above 0.5 px. The model labels are `gdps_blue` for GDPS with blue-edge registration and `v9` for Roman Grism Trace with the same registration. Detector summaries use retained exposures. The packaged model uses all 36 retained exposures, so an example run need not reproduce a fold prediction.

![Exposure coverage and P90 by detector for GDPS and v9](images/validation.png)

This repository contains the frozen prediction model and summarized checks. Rebuilding the calibration requires the separate survey catalog, masks and L2 products.
