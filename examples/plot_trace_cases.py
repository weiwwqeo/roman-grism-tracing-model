"""Reproduce the two README figures from G28 WFI08/09 and G30 WFI04 L2 files."""

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm
from matplotlib.lines import Line2D

from roman_trace import ExposureProjector, open_l2, order2_dx

INK = "#142e46"
GREY = "#47647a"
TEAL = "#00f2d5"
AMBER = "#ffad54"
DQ_MASK = 3239616427  # PFAC hard quality mask used for these cutouts


def panel(title, source, height, ylabel, xlabel):
    fig = plt.figure(figsize=(11, height), facecolor="white")
    fig.text(0.08, 1 - 0.39 / height, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.967, 1 - 0.38 / height, source, fontsize=12, ha="right", color=GREY)
    ax = fig.add_axes([0.08, 0.72 / height, 0.887, 1 - 1.78 / height])
    ax.set_facecolor("#eaf0f4")
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=GREY, labelsize=11, length=3, pad=5)
    ax.set_xlabel(xlabel, fontsize=12, color=INK, labelpad=7)
    ax.set_ylabel(ylabel, fontsize=12, color=INK, labelpad=6)
    return fig, ax


def strip(path, segment, blue=False):
    """Sample every native row. Only the +2 image follows a curved baseline."""
    rows = np.arange(np.ceil(segment.y[0]), np.floor(segment.y[-1]) + 1, dtype=int)
    wave = np.interp(rows, segment.y, segment.wavs)
    x = np.interp(rows, segment.y, segment.x)
    if blue:
        ref = x - order2_dx(segment.sca, segment.x0, segment.y0, wave)
    else:
        ref = np.full(len(x), np.rint(np.median(x)))
    off = np.arange(-33, 34)
    j = np.rint(ref).astype(int)
    idx = rows[:, None], j[:, None] + off
    with open_l2(path) as det:
        pixels = np.asarray(det.roman["data"])[idx]
        dq = np.asarray(det.roman["dq"])[idx]
    pixels = np.where((dq & DQ_MASK) == 0, pixels, np.nan)
    pixels -= np.nanmedian(pixels, axis=1, keepdims=True)
    if blue:
        pixels = np.stack([np.interp(off + d, off, row) for d, row in zip(ref - j, pixels)])
    return wave, off, pixels, x - ref


def draw_pixels(ax, wave, off, pixels, low, high):
    ax.pcolormesh(
        wave,
        off,
        pixels.T,
        shading="nearest",
        cmap="gray",
        norm=AsinhNorm(linear_width=high / 10, vmin=low, vmax=high),
    )


def cross(paths, dest):
    with ExposureProjector(paths, "G28", orders=(1,), allow_partial=True) as p:
        track = p.project(149867, 265.44319576631193, 73.17316977279923)[149867, 1]
    by_sca = {}
    for path in paths:
        with open_l2(path) as det:
            by_sca[det.sca] = path
    assert [s.sca for s in track.segments] == [9, 8] and len(track.gaps) == 1
    fig, ax = panel(
        "One first-order spectrum on two detectors",
        "G28   /   ID 149867",
        3.95,
        "Column offset [px]",
        "Calibrated wavelength [µm]",
    )
    fig.text(0.08, 0.80, "Roman G150    /    L2 pixels", color=GREY, fontsize=11.5)
    fig.legend(
        [Line2D([], [], color="#008c81", lw=2)],
        ["Predicted +1 trace"],
        frameon=False,
        loc="center right",
        bbox_to_anchor=(0.98, 0.815),
        labelcolor=INK,
        fontsize=11.5,
    )
    for s in track.segments:
        wave, off, pixels, dx = strip(by_sca[s.sca], s)
        high = np.nanpercentile(pixels[:, 21:46], 99.8)
        draw_pixels(ax, wave, off, pixels, -0.008 * high, high)
        ax.plot(wave, dx, c=TEAL, lw=1.7)
        ax.text(
            s.wavs.mean(),
            11.3,
            f"WFI{s.sca:02}",
            color="white",
            ha="center",
            va="center",
            weight="bold",
            fontsize=12,
        )
    a, b = track.gaps[0]
    center = (track.grid[a] + track.grid[b - 1]) / 2
    ax.text(center, 2.3, "Detector gap", ha="center", weight="bold", color=INK, fontsize=14)
    ax.text(center, -2.4, "No L2 coverage", ha="center", color=GREY, fontsize=11.5)
    ax.set(xlim=track.grid[[0, -1]], ylim=(-15, 15), yticks=[-10, 0, 10])
    fig.savefig(dest / "G28-cross-detector.png", dpi=175)
    plt.close(fig)


def second(path, dest):
    with ExposureProjector([path], "G30", orders=(2,), allow_partial=True) as p:
        t = p.project(92793, 265.0209203470136, 73.06348161578761)[92793, 2]
    (s,) = [part for part in t.segments if part.mode == "blue"]
    assert s.sca == 4
    wave, off, pixels, dx = strip(path, s, blue=True)
    fig, ax = panel(
        "The blue end of the second order",
        "G30   /   WFI04   /   ID 92793",
        4.3,
        "Δx from GDPS [px]",
        "GDPS +2 wavelength label [µm]",
    )
    draw_pixels(ax, wave, off, pixels, -0.035, 0.40)
    ax.axhline(0, color=AMBER, lw=1.8, ls="--")
    ax.plot(wave, dx, c=TEAL, lw=2)
    edges = [0.990, 1.020, 1.050, 1.080, 1.110, 1.150]
    # The local maxima in these five bands are unambiguous for this source.
    for left, right in itertools.pairwise(edges):
        use = (wave >= left) & (wave < right)
        profile = np.nanmedian(pixels[use], axis=0)
        i = np.nanargmax(np.where(abs(off) <= 13, profile, np.nan))
        a, b, c = profile[i - 1 : i + 2]
        peak = off[i] + 0.5 * (c - a) / (2 * b - a - c)
        ax.scatter(
            wave[use].mean(),
            peak,
            facecolors="none",
            edgecolors=INK,
            s=76,
            lw=3.5,
            zorder=3,
        )
        ax.scatter(
            wave[use].mean(),
            peak,
            facecolors="none",
            edgecolors="white",
            s=76,
            lw=1.6,
            zorder=4,
        )
        print(
            f"{wave[use].mean():.4f} um   measured {peak:+.2f}   predicted {dx[use].mean():+.2f} px"
        )
    fig.legend(
        [
            Line2D([], [], ls="--", color="#ca6803", lw=2),
            Line2D([], [], color="#008c81", lw=2),
            Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=8, mew=1.5),
        ],
        ["GDPS + pointing", "Corrected +2 trace", "L2 profile peak"],
        loc="center left",
        bbox_to_anchor=(0.067, 0.81),
        ncol=3,
        frameon=False,
        fontsize=11.5,
        labelcolor=INK,
    )
    ax.set(
        xlim=(0.99, 1.15),
        ylim=(-14, 5),
        yticks=[-12, -8, -4, 0, 4],
        xticks=np.linspace(0.99, 1.15, 9),
    )
    fig.savefig(dest / "G30-order2-blue.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("g28", nargs=2, type=Path, help="G28 WFI08 and WFI09")
    parser.add_argument("g30", type=Path, help="G30 WFI04")
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cross(args.g28, args.out)
    second(args.g30, args.out)
