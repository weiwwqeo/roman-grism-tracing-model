"""Reproduce the G01 figures with the installed v9 package. No ASDF files required."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator

from roman_trace import Registration, TraceModel
from roman_trace.model import SCALE, configuration, native_position

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED = "#11213a", "#506686"
STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": "#354969",
    "axes.edgecolor": "#778ca7",
    "axes.linewidth": 0.65,
    "xtick.color": "#405676",
    "ytick.color": "#405676",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
}
RAIN = LinearSegmentedColormap.from_list(
    "source_x",
    [
        "#6823de",
        "#4252ec",
        "#0c9cfa",
        "#00c9d3",
        "#28df9b",
        "#adea75",
        "#fbd45c",
        "#ff8631",
        "#ee3025",
    ],
)
HEAT = colormaps["coolwarm"]
DIRECT = Normalize(0, 4087)
TICKS = [0, 1022, 2044, 3066, 4087]
CENTERS = configuration()["detector_model"]["xy_centers"]


def load_g01():
    """One row per spectrum. Empty measurement slots are kept as NaN."""
    data = pd.read_csv(ROOT / "notebooks/data/G01_geometry.csv")
    model = TraceModel(Registration.read(ROOT / "examples/G01.json"))
    blocks = {}
    for n, t in data.groupby("sca"):
        n = int(n)
        x0, y0, u, v = [t[k].to_numpy() for k in ("x0", "y0", "u_deg", "v_deg")]
        rows, obs = [
            t[[f"{key}{i}" for i in range(15)]].to_numpy(float) for key in ("row", "obs")
        ]
        x, y = model.predict(u, v, n, direct_xy=(x0, y0))
        if not (
            np.isfinite(x + y).all() and np.array_equal(np.isfinite(rows), np.isfinite(obs))
        ):
            raise ValueError(f"Invalid G01 sample on SCA {n}")
        blocks[n] = dict(
            n=n,
            x0=x0,
            y0=y0,
            u=u,
            v=v,
            rows=rows,
            obs=obs,
            x=x,
            y=y,
            count=int(np.isfinite(obs).sum()),
        )
    return model, blocks


def magnified_x(x, y, scale=50):
    """Preserve the best fitting straight line and scale only its residual."""
    dy = y - y.mean(axis=1, keepdims=True)
    slope = (dy * x).sum(axis=1, keepdims=True) / (dy**2).sum(axis=1, keepdims=True)
    line = x.mean(axis=1, keepdims=True) + dy * slope
    return line + scale * (x - line)


def field_grid(model, n):
    """Evaluate v9 at y=y0 on a regular detector grid via the bundled FPA map."""
    x, y = np.meshgrid(*[np.linspace(0, 4087, 35)] * 2)
    x0, y0 = x.ravel(), y.ravel()
    cx, cy = CENTERS[n]
    fx, fy = 100 * cx + 2044.5 - x0, 100 * cy - 2044.5 + y0
    # Invert the nearly affine direct-position mapping, whose axes have opposite parity.
    for _ in range(10):
        a, b = native_position(n, fx, fy)
        fx += a - x0
        fy += y0 - b
    a, b = native_position(n, fx, fy)
    if np.max(np.hypot(a - x0, b - y0)) > 1e-5:
        raise ValueError(f"Inversion failed on SCA {n}")
    pred, w = model.at_rows(fx * SCALE, fy * SCALE, n, y0[:, None], direct_xy=(x0, y0))
    if not np.isfinite(pred).all():
        raise ValueError(f"Direct-image row outside the model on SCA {n}")
    return x, y, (pred[:, 0] - x0).reshape(x.shape)


def l2_intercepts(model, b):
    """Shift the model curve to each star using its median measured x residual."""
    x0, y0 = b["x0"], b["y0"]
    rows = np.column_stack([y0, b["rows"]])
    pred, _ = model.at_rows(b["u"], b["v"], b["n"], rows, direct_xy=(x0, y0))
    if (
        not np.isfinite(pred[:, 0]).all()
        or not np.isfinite(pred[:, 1:][np.isfinite(b["obs"])]).all()
    ):
        raise ValueError("No valid row inversion for a measured position")
    return pred[:, 0] - x0 + np.nanmedian(b["obs"] - pred[:, 1:], axis=1)


def detector(ax, b, detail=False):
    ax.set(
        xlim=(0, 4087),
        ylim=(0, 4087),
        xticks=[0, 2044, 4087],
        yticks=[0, 2044, 4087],
        aspect="equal",
    )
    for spine in ax.spines.values():
        spine.set_color("#f14d90")
        spine.set_linewidth(0.95 if detail else 0.7)
    if detail:
        ax.set(xlabel="Direct image  x₀  (px)", ylabel="Direct image  y₀  (px)")


def traces(ax, b, detail=False, scale=50):
    detector(ax, b, detail)
    paths = np.stack([magnified_x(b["x"], b["y"], scale), b["y"]], axis=-1)
    ax.add_collection(
        LineCollection(paths, colors="#101927", lw=1.05 if detail else 0.8, alpha=0.88)
    )
    ax.scatter(
        b["x0"],
        b["y0"],
        c=b["x0"],
        cmap=RAIN,
        norm=DIRECT,
        marker="s",
        s=40 if detail else 14,
        edgecolors="white",
        linewidths=0.25,
        zorder=4,
    )


def bar(fig, box, cmap, norm, ticks, label):
    cb = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=fig.add_axes(box),
        orientation="horizontal",
    )
    cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=9, length=2)
    cb.outline.set_visible(False)
    cb.set_label(label)


def overview(blocks, scale=50):
    """Display all 18 detectors in the GDPS focal-plane layout."""
    with rc_context(STYLE):
        fig = plt.figure(figsize=(20, 20 * 21 / 29))
        fig.text(
            0.033,
            0.962,
            "Source positions and first-order traces",
            weight="bold",
            fontsize=23,
        )
        fig.text(
            0.033,
            0.928,
            f"Black lines show v9 traces with the nonlinear part enlarged {scale:g}×.  Squares mark direct-image positions.",
            fontsize=13,
            color=MUTED,
        )
        fig.text(
            0.967,
            0.966,
            "ROMAN   /   WFI GRISM   +1      •      G01",
            fontsize=14,
            weight="bold",
            ha="right",
        )
        n = sum(len(b["x0"]) for b in blocks.values())
        samples = sum(b["count"] for b in blocks.values())
        fig.text(
            0.967,
            0.929,
            f"{n:,} spectra    /    {samples:,} L2 samples    /    1.065–1.835 µm",
            fontsize=12,
            color=MUTED,
            ha="right",
        )
        for n, (cx, cy) in CENTERS.items():
            b = blocks[n]
            # Millimetres to equivalent pixels. Detector x runs toward decreasing MPA X.
            ax = fig.add_axes(
                [
                    (-100 * cx - 2044 + 14500) / 29000,
                    (100 * cy - 2044 + 12250) / 21000,
                    4088 / 29000,
                    4088 / 21000,
                ]
            )
            traces(ax, b, scale=scale)
            ax.tick_params(
                labelsize=8,
                direction="in",
                length=2,
                pad=2,
                labelbottom=n % 3 == 0,
                labelleft=n in (16, 17, 18),
            )
            box = dict(facecolor="white", edgecolor="none", alpha=0.95, pad=1.8)
            ax.text(
                0.018,
                0.978,
                f"WFI{n:02}",
                transform=ax.transAxes,
                va="top",
                fontsize=9.6,
                weight="bold",
                bbox=box,
                zorder=5,
            )
            ax.text(
                0.983,
                0.978,
                f"N = {len(b['x0'])}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.5,
                bbox=box,
                zorder=5,
            )
        bar(fig, [0.252, 0.061, 0.496, 0.011], RAIN, DIRECT, TICKS, "Direct-image x₀  (px)")
        fig.text(
            0.011,
            0.5,
            "Detector y₀  (px)",
            rotation=90,
            va="center",
            color=MUTED,
            fontsize=12,
        )
        fig.text(0.035, 0.054, "Detector x₀  (px)  →", fontsize=11, color=MUTED)
        fig.text(0.966, 0.054, "−X  →      +Y  ↑", fontsize=12, color=MUTED, ha="right")
        return fig


def detail(model, b, scale=50):
    """One SCA. The middle and right panels always use native pixel scales."""
    x0, y0 = b["x0"], b["y0"]
    dx, dy = b["x"] - x0[:, None], b["y"] - y0[:, None]
    my, mx = b["rows"] - y0[:, None], b["obs"] - x0[:, None]
    gx, gy, g = field_grid(model, b["n"])
    inter = l2_intercepts(model, b)
    mid = g[17, 17]
    span = max(40, 5 * np.ceil(abs(g - mid).max() / 5))
    norm = Normalize(mid - span - 2, mid + span + 2)
    with rc_context(STYLE):
        fig = plt.figure(figsize=(17, 7.25))
        fig.text(
            0.042,
            0.949,
            f"G01   /   WFI{b['n']:02}     •     Roman GRISM +1",
            weight="bold",
            fontsize=20,
        )
        fig.text(
            0.958,
            0.944,
            f"{len(x0):,} multiband sources    /    {b['count']:,} L2 samples",
            ha="right",
            fontsize=13,
        )
        fig.text(
            0.042,
            0.899,
            "1.065–1.835 µm    /    Only the departure from each best-fit straight line is scaled in the left panel.",
            fontsize=11,
            color=MUTED,
        )
        left, centre, right = [
            fig.add_axes([0.06 + j * 0.324, 0.234, 0.259, 0.259 * 17 / 7.25])
            for j in range(3)
        ]
        traces(left, b, True, scale)
        for ax, title in zip(
            (left, centre, right),
            [
                f"Source positions and traces  ·  {scale:g}×",
                "Trace offsets  ·  v9 and L2",
                "Field model and L2  ·  Δy = 0",
            ],
        ):
            ax.set_title(title, pad=8, weight="bold", fontsize=12)
            ax.tick_params(labelsize=9)
        colors = RAIN(DIRECT(x0))
        centre.set_axisbelow(True)
        centre.grid(True, lw=0.46, color="#e1e7ee")
        centre.axvline(0, c="#8092a5", lw=0.6, ls="--")
        centre.add_collection(
            LineCollection(np.stack([dy, dx], axis=-1), colors=colors, lw=0.8, alpha=0.8)
        )
        centre.scatter(
            my.ravel(),
            mx.ravel(),
            c=np.repeat(colors, 15, axis=0),
            s=5.4,
            edgecolors="none",
            zorder=3,
        )
        limit = max(62, np.nanmax(abs(mx - mid)) + 5, np.max(abs(dx - mid)) + 5)
        centre.set(
            xlim=(min(-650, dy.min() - 15), max(480, dy.max() + 15)),
            ylim=(mid - limit, mid + limit),
            xlabel="Dispersion   Δy = y − y₀   (px)",
            ylabel="Cross-dispersion   Δx = x − x₀   (px)",
        )
        centre.yaxis.set_major_locator(MaxNLocator(6))
        detector(right, b, True)
        right.contourf(
            gx,
            gy,
            g,
            levels=np.linspace(norm.vmin, norm.vmax, 19),
            norm=norm,
            cmap=HEAT,
            extend="both",
        )
        right.scatter(
            x0,
            y0,
            c=inter,
            cmap=HEAT,
            norm=norm,
            marker="s",
            s=39,
            edgecolors=INK,
            linewidths=0.65,
        )
        bar(
            fig,
            [0.13, 0.104, 0.38, 0.014],
            RAIN,
            DIRECT,
            TICKS,
            "Source x₀  (px)   /   left and middle panels",
        )
        bar(
            fig,
            [0.707, 0.104, 0.259, 0.014],
            HEAT,
            norm,
            np.round(np.linspace(mid - span, mid + span, 5), 1),
            "Cross-dispersion intercept  (px)",
        )
        return fig


def main():
    model, blocks = load_g01()
    images = ROOT / "docs/images"
    output = ROOT / "docs"
    output.mkdir(exist_ok=True)
    with PdfPages(output / "G01-v9-atlas.pdf") as pdf:
        fig = overview(blocks)
        pdf.savefig(fig)
        fig.savefig(images / "G01-traces.png", dpi=122)
        plt.close(fig)
        for n, b in blocks.items():
            fig = detail(model, b)
            pdf.savefig(fig)
            if n == 3:
                fig.savefig(images / "G01-WFI03.png", dpi=135)
            plt.close(fig)
            print(
                f"WFI{n:02}   {len(b['x0'])} spectra   {b['count']} L2 samples", flush=True
            )


if __name__ == "__main__":
    main()
