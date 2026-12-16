# Example data

## G28 · Registration and one held-out spectrum

These compact products belong to Roman Dataset O, GRISM exposure G28. The notebook uses the v9 release and needs no survey directory or network access.

| File | Contents |
|---|---|
| blue_edges.csv | 682 preselected, non-test reference stars across 18 detectors. Columns fx and fy use unregistered FPA equivalent pixels, while xm and ym are measured native SCA positions at the blue edge. All four values are in pixels |
| source.json | WFI07 source #33580. Field angles are unregistered degrees, direct_xy is its projected undispersed detector position. xmin and ymin are the first included detector column and row |
| centroids.csv | 15 native detector rows and measured x coordinates. The source is disjoint from the edge fit and the v9 calibration |
| trace.png | Display crop of the standard L2 array. Horizontal coordinate increases with detector row, vertical coordinate increases with column. Bad pixels from the two low DQ bits appear blue. Values were clipped to display percentiles 12 and 99.84 and quantized to 8 bits |

The crop is for visual comparison only. Use the tabulated centroids for residuals. The comparison uses identical registration for the baseline and v9. The first-order geometry does not use these 15 measurements to place the line.

## G01 · Geometry atlas

`G01_geometry.csv` contains 1,264 detector projections with 15,721 usable L2 measurements. The direct positions lie on the detector. Each spectrum has at least six clean, usable centroids after removing flagged neighbor candidates. We use eligible multiband point sources from the reference and test lists, without selecting for agreement with v9. G01 was excluded from both reference fits.

Each row contains the detector number, direct x0 and y0 in native pixels, and unregistered u_deg and v_deg from the G01 GWCS. For index j from 0 through 14, rowj and obsj are the native y and measured x in the same wavelength bin. Empty pairs indicate missing or rejected windows. The atlas includes neither sky catalog identifiers nor L2 arrays.

For the field map, the plotting script inverts the bundled direct-position approximation on a grid and evaluates the same registered v9 model at y = y0. The square colours are estimates that hold the shape of each predicted trace fixed and add its median L2 residual to its model intercept.
