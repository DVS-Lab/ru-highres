"""Render a supplementary spatial sensitivity figure from aggregate estimates."""

import argparse
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

INK = "#151515"
STYLES = {"P": ("#51469A", "D"), "U": ("#007C58", "^"), "T": (INK, "o")}
SCALES = ["native", "pool2", "pool3", "detail3"]
LABELS = ["Native", "2 mm", "3 mm", "Detail"]


def select(frame):
    rows = frame[
        (frame.direction == "both")
        & (frame.metric.isin(STYLES))
        & frame.region.isin(["VS", "DS", "VS-DS"])
        & frame.comparison.isin(SCALES + ["native-pool3"])
    ]
    clean = rows[["region", "metric", "comparison", "n", "mean", "low", "high", "p"]]
    data = clean.set_index(["region", "metric", "comparison"], verify_integrity=True)
    if len(data) != 45 or not data.n.eq(19).all() or not np.isfinite(data).all().all():
        raise ValueError("Expected complete paired estimates")
    for region in ("VS", "DS", "VS-DS"):
        for key in SCALES + ["native-pool3"]:
            p, u, t = [data.at[(region, k, key), "mean"] for k in ("P", "U", "T")]
            np.testing.assert_allclose(p - u, t, atol=1e-10)
    return data


def number(x, _):
    return f"{x:.2f}".rstrip("0").rstrip(".").replace("-", "\N{MINUS SIGN}")


def plot(data):
    fig = plt.figure(figsize=(180 / 25.4, 134 / 25.4))

    def point(ax, row, metric, loc, vertical=True, hollow=False):
        color, marker = STYLES[metric]
        x, y = (loc, row["mean"]) if vertical else (row["mean"], loc)
        span = [[row["mean"] - row.low], [row.high - row["mean"]]]
        ax.errorbar(
            x,
            y,
            **{"yerr" if vertical else "xerr": span},
            fmt=marker,
            markersize=5.5 if marker == "^" else 4.7,
            markeredgewidth=0.95,
            mfc="white" if hollow else color,
            color=color,
            elinewidth=1,
            capsize=2,
            zorder=4,
        )

    def title(x, y, letter, text):
        fig.text(x, y, letter, fontsize=15, weight="bold", va="center")
        fig.text(x + 0.04, y, text, fontsize=10.5, weight="bold", va="center")

    zero = dict(color="#737373", lw=0.65, ls=(0, (3, 2)), zorder=0)
    titles = ["Ventral striatum (VS)", "Dorsal striatum (DS)"]
    for j, region in enumerate(["VS", "DS"]):
        title(0.01 + 0.49 * j, 0.96, "AB"[j], titles[j])
        ax = fig.add_axes([0.108 + 0.485 * j, 0.575, 0.375, 0.277])
        ax.set(
            xlim=(-0.58, 3.6),
            ylim=(-0.10, 0.10),
            xticks=range(4),
            xticklabels=LABELS,
            yticks=[-0.1, -0.05, 0, 0.05, 0.1],
        )
        ax.yaxis.set_major_formatter(FuncFormatter(number))
        ax.axhline(0, **zero)
        ax.axvline(2.51, color="#B7B7B7", lw=0.65)
        if not j:
            ax.set_ylabel("Cross-game prediction (partial r)")
        for metric, dx in [("P", -0.105), ("U", 0.105)]:
            values = [data.loc[region, metric, key] for key in SCALES]
            ax.plot(
                np.arange(3) + dx,
                [v["mean"] for v in values[:3]],
                color=STYLES[metric][0],
                lw=0.95,
            )
            for i, row in enumerate(values):
                point(ax, row, metric, i + dx, hollow=i == 3)
    handles = [
        Line2D([], [], marker=m, color=c, linestyle="", ms=5)
        for c, m in (STYLES["P"], STYLES["U"])
    ]
    fig.legend(
        handles,
        ["Programmed probability (P)", "Modeled revision (U)"],
        loc="center",
        bbox_to_anchor=(0.5, 0.902),
        frameon=False,
        ncol=2,
        columnspacing=2.5,
        handletextpad=0.35,
        handlelength=1,
        fontsize=9,
    )
    title(0.01, 0.46, "C", "Change with 3 mm pooling")
    title(0.5, 0.46, "D", "Regional difference in P minus U")
    ax = fig.add_axes([0.123, 0.119, 0.348, 0.278])
    ax.axvline(0, **zero)
    ax.axhline(0.5, color="#B7B7B7", lw=0.65)
    ax.set(
        yticks=[2, 1, 0],
        yticklabels=["VS", "DS", "VS \N{MINUS SIGN} DS"],
        ylim=(-0.55, 2.55),
        xlim=(-0.104, 0.064),
        xticks=[-0.1, -0.05, 0, 0.05],
        xlabel="Native minus 3 mm (change in r)",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(number))
    for loc, region in enumerate(["VS-DS", "DS", "VS"]):
        for k, dy in [("P", 0.14), ("U", -0.14)]:
            point(ax, data.loc[region, k, "native-pool3"], k, loc + dy, False)
    ax = fig.add_axes([0.665, 0.119, 0.305, 0.278])
    ax.axvline(0, **zero)
    ax.axhline(0.53, color="#B7B7B7", lw=0.65)
    ax.set(
        yticks=[4, 3, 2, 1, 0],
        yticklabels=LABELS + ["Native \N{MINUS SIGN} 3 mm"],
        ylim=(-0.55, 4.55),
        xlim=(-0.102, 0.215),
        xticks=[-0.1, 0, 0.1, 0.2],
        xlabel="(P \N{MINUS SIGN} U) in VS minus DS",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(number))
    for i, k in enumerate(SCALES + ["native-pool3"]):
        point(ax, data.loc["VS-DS", "T", k], "T", 4 - i, False, i == 3)
    for ax in fig.axes:
        ax.tick_params(width=0.72, length=3, pad=3)
    fig.text(
        0.5,
        0.016,
        "Open symbols: deviations from 3 mm cube means. Bars: pointwise 95% confidence intervals (N = 19).",
        ha="center",
        fontsize=8,
    )
    return fig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("estimates", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    data = select(pd.read_csv(args.estimates, sep="\t"))
    args.out.mkdir()
    data.to_csv(args.out / "Figure_S3.csv")
    with mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8.6,
            "axes.labelsize": 9,
            "text.color": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.72,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "spatial-sensitivity",
        }
    ):
        fig = plot(data)
        for ext in ["pdf", "svg", "png", "tiff"]:
            opts = {}
            if ext == "tiff":
                opts["pil_kwargs"] = {"compression": "tiff_lzw"}
            if ext in ["pdf", "svg"]:
                opts["metadata"] = (
                    {"CreationDate": None} if ext == "pdf" else {"Date": None}
                )
            fig.savefig(
                args.out / ("Figure_S3." + ext),
                dpi=600 if ext == "tiff" else 210,
                **opts,
            )
        plt.close(fig)


if __name__ == "__main__":
    main()
