#!/usr/bin/env python3
"""
Plot the E-Nash MRS scaling CSVs produced by test_scaling.py /
test_formula_scaling.py as the paper's runtime figures.

Usage:
  python plot_scaling.py CSV OUT_PNG --title TITLE [--xlabel LABEL]
                         [--timeout SECONDS]

Rows with time_ms == -1 are timeouts; the first timeout of each family is
drawn as an X marker on the timeout line, and subsequent (skipped) rows are
ignored.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FAMILY_LABELS = {
    "gr1_gr1": "GR(1)-GR(1)",
    "gr1_ltl": "GR(1)-LTL",
    "ltl_ltl": "LTL-LTL",
}
FAMILY_COLOURS = {
    "gr1_gr1": "#1b9e77",
    "gr1_ltl": "#d95f02",
    "ltl_ltl": "#7570b3",
}


def load_rows(csv_path):
    r"""Read a scaling CSV into plot rows, one per (family, x, runtime) point.

    `time_ms == -1` marks a timeout. Only the *first* timeout of each family is
    kept as a point (drawn as an X on the timeout line); later rows for that
    family were skipped rather than run, so plotting them would suggest
    measurements that were never taken.
    """
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            family = (row.get("family") or "").strip().lower()
            x_raw = (row.get("agents") or row.get("scale") or "").strip()
            t_raw = (row.get("time_ms") or "").strip()
            try:
                x = int(x_raw)
                t_ms = int(t_raw)
            except ValueError:
                continue
            if x < 0:
                continue
            rows.append((family, x, t_ms))
    return rows


def main():
    r"""Render one scaling CSV as a runtime panel of the paper's scaling figure.

    Wall-clock seconds on a logarithmic axis, one curve per case-and-method
    family, with the timeout drawn as a horizontal cutoff and crosses marking
    each family's first timeout.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", type=Path)
    ap.add_argument("out_png", type=Path)
    ap.add_argument("--title", required=True)
    ap.add_argument("--xlabel", default="Number of Agents")
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    rows = load_rows(args.csv_path)
    families = sorted({f for f, _, _ in rows if f in FAMILY_LABELS})

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)

    for fam in families:
        pts = sorted((x, t) for f, x, t in rows if f == fam)
        xs_done, ys_done = [], []
        x_to = None
        for x, t_ms in pts:
            if t_ms >= 0:
                xs_done.append(x)
                ys_done.append(max(t_ms, 1) / 1000.0)
            elif x_to is None:
                x_to = x
        colour = FAMILY_COLOURS[fam]
        line_xs = list(xs_done)
        line_ys = list(ys_done)
        if x_to is not None:
            line_xs.append(x_to)
            line_ys.append(args.timeout)
        ax.plot(line_xs, line_ys, "-", color=colour, linewidth=1.8, zorder=2)
        ax.plot(xs_done, ys_done, "o", color=colour, markersize=5.5, zorder=3)
        if x_to is not None:
            ax.plot([x_to], [args.timeout], "X", color=colour, markersize=8.5, zorder=4)

    ax.axhline(args.timeout, color="#c0522a", linestyle="--", linewidth=1.2, zorder=1)
    ax.annotate(
        f"{int(args.timeout // 60)} minute timeout",
        xy=(0.99, args.timeout),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        fontsize=9,
        color="#c0522a",
    )

    ax.set_yscale("log")
    ax.set_xlabel(args.xlabel)
    ax.set_ylabel("Runtime (log scale, seconds)")
    ax.set_title(args.title)
    xs_all = sorted({x for _, x, _ in rows})
    if xs_all:
        ax.set_xticks([x for x in xs_all if x <= max(xs_all)])
    ax.grid(True, which="both", axis="both", alpha=0.25)

    handles = [
        Line2D([0], [0], color=FAMILY_COLOURS[f], marker="o", label=FAMILY_LABELS[f])
        for f in families
    ]
    handles += [
        Line2D([0], [0], color="black", marker="o", linestyle="None", label="Completed"),
        Line2D([0], [0], color="black", marker="X", linestyle="None", label="Timeout"),
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png)
    print(f"wrote {args.out_png}")


if __name__ == "__main__":
    main()
