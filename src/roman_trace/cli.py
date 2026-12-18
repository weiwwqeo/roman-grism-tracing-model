"""Command line for one registration per exposure and one catalog per SCA."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import Grism, Registration, TraceModel, __version__, open_l2


def main():
    parser = argparse.ArgumentParser(prog="roman-trace")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    fit = sub.add_parser("register", help="Solve the common FPA motion from L2 blue edges")
    fit.add_argument(
        "manifest",
        type=Path,
        help="CSV with sca,file. Relative paths are relative to this CSV.",
    )
    fit.add_argument(
        "stars", help="CSV with sca,ID,x,y,mag for isolated multiband point sources"
    )
    fit.add_argument("-o", "--output", required=True)
    fit.add_argument(
        "--diagnostics", help="Write all measured edge positions and flags to CSV"
    )
    predict = sub.add_parser("predict", help="Predict all sources in a single SCA catalog")
    predict.add_argument("l2")
    predict.add_argument("catalog", help="CSV with ID,x,y and optional sca")
    predict.add_argument("registration")
    predict.add_argument("-o", "--output", required=True)
    predict.add_argument("--samples", type=int, default=101)
    for cmd in (fit, predict):
        cmd.add_argument(
            "--calibrated",
            action="store_true",
            help="Use the PFAC wavelength solution and matching registration. Set on both commands.",
        )
    a = parser.parse_args()
    if a.cmd == "register":
        import pandas as pd

        from .registration import register_exposure

        f = pd.read_csv(a.manifest)
        if f.sca.duplicated().any():
            parser.error("Use only one file per SCA")
        paths = {r.sca: a.manifest.parent / r.file for r in f.itertuples()}
        reg, tab = register_exposure(paths, pd.read_csv(a.stars), calibrated=a.calibrated)
        reg.write(a.output)
        if a.diagnostics:
            tab.to_csv(a.diagnostics, index=False)
        print(
            f"{tab.train.sum()} blue edges on {tab[tab.train].sca.nunique()} detectors",
            reg,
        )
    else:
        if a.samples < 2:
            parser.error("Need at least two wavelength samples")
        model = (Grism if a.calibrated else TraceModel)(Registration.read(a.registration))
        w = np.linspace(1.065, 1.835, a.samples)
        with open_l2(a.l2) as det, open(a.catalog, newline="") as inp:
            rows = [
                r for r in csv.DictReader(inp) if "sca" not in r or int(r["sca"]) == det.sca
            ]
            if not rows:
                parser.error("No sources on the requested SCA")
            with open(a.output, "w", newline="") as stream:
                out = csv.writer(stream)
                out.writerow(["ID", "sca", "wave_um", "x", "y", "on_detector"])
                for start in range(0, len(rows), 512):
                    g = rows[start : start + 512]
                    x, y = det.predict(
                        model, [float(r["x"]) for r in g], [float(r["y"]) for r in g], w
                    )
                    for src, u, v in zip(g, x, y):
                        out.writerows(
                            (
                                src["ID"],
                                det.sca,
                                l,
                                s,
                                t,
                                0 <= s < 4088 and 0 <= t < 4088,
                            )
                            for l, s, t in zip(w, u, v)
                        )


if __name__ == "__main__":
    main()
