"""Run with the 18 G28 L2 paths, in any order."""

import sys

from roman_trace import ExposureProjector


def main(paths):
    ids = [149867, 194007, 106750]
    ra = [265.44319576631193, 264.9714557074829, 264.82840628382615]
    dec = [73.17316977279923, 73.26146813315738, 73.08876357867476]
    with ExposureProjector(paths, "G28") as projector:
        traces = projector.project(ids, ra, dec)

    for (source_id, order), trace in traces.items():
        print(source_id, f"+{order}", "covered samples", trace.covered.sum())
        for seg in trace.segments:
            print(
                f"  WFI{seg.sca:02d} {seg.mode} {seg.wavs[0]:.4f}–{seg.wavs[-1]:.4f} µm",
                f"first pixel ({seg.x[0]:.2f}, {seg.y[0]:.2f})",
                f"direct on this SCA: {seg.direct_on_detector}",
            )
        for left, right in trace.gaps:
            print(f"  uncovered {trace.grid[left]:.4f}–{trace.grid[right - 1]:.4f} µm")


if __name__ == "__main__":
    main(sys.argv[1:])
