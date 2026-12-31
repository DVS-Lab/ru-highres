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
SCALES = ["native", "pool2", "pool3"]
LABELS = ["Native", "2 mm", "3 mm"]
CHANGES = ["native-pool2", "native-pool3"]
REGIONS = ["VS", "DS", "VS-DS"]


def select(frame):
    rows = frame[
        (frame.direction == "both")
        & (frame.metric.isin(STYLES))
        & frame.region.isin(REGIONS)
        & frame.comparison.isin(SCALES + CHANGES)
    ]
    clean = rows[["region", "metric", "comparison", "n", "mean", "low", "high", "p"]]
    data = clean.set_index(
        ["region", "metric", "comparison"], verify_integrity=True
    ).sort_index()
    expected = pd.MultiIndex.from_product([REGIONS, list(STYLES), SCALES + CHANGES])
    if (
        not data.index.equals(expected.sort_values())
        or not data.n.eq(19).all()
        or not np.isfinite(data).all().all()
    ):
        raise ValueError("Expected complete paired estimates")
    for region in REGIONS:
        for key in SCALES + CHANGES:
            p, u, t = [data.at[(region, k, key), "mean"] for k in ("P", "U", "T")]
            np.testing.assert_allclose(p - u, t, atol=1e-10)
        # Check the sign and width, but always plot the original paired intervals.
        for metric in STYLES:
            values = data.loc[(region, metric), "mean"]
            for scale, change in zip(SCALES[1:], CHANGES, strict=True):
                np.testing.assert_allclose(
                    values["native"] - values[scale], values[change], atol=1e-10
                )
    return data


def number(x, _):
    return f"{x:.2f}".rstrip("0").rstrip(".").replace("-", "\N{MINUS SIGN}")


def plot(data):
    fig = plt.figure(figsize=(180 / 25.4, 145 / 25.4))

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
        ax = fig.add_axes([0.108 + 0.485 * j, 0.596, 0.375, 0.254])
        ax.set(
            xlim=(-0.48, 2.48),
            ylim=(-0.10, 0.10),
            xticks=range(3),
            xticklabels=LABELS,
            yticks=[-0.1, -0.05, 0, 0.05, 0.1],
        )
        ax.yaxis.set_major_formatter(FuncFormatter(number))
        ax.axhline(0, **zero)
        ax.get_xticklabels()[1].set_weight("bold")
        if not j:
            ax.set_ylabel("Cross-game prediction (partial r)")
        for metric, dx in [("P", -0.105), ("U", 0.105)]:
            values = [data.loc[region, metric, key] for key in SCALES]
            ax.plot(
                np.arange(3) + dx,
                [v["mean"] for v in values],
                color=STYLES[metric][0],
                lw=0.95,
            )
            for i, row in enumerate(values):
                point(ax, row, metric, i + dx, hollow=i == 2)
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
    title(0.01, 0.49, "C", "Change with spatial pooling")
    title(0.5, 0.49, "D", "Regional difference in P minus U")
    ax = fig.add_axes([0.174, 0.118, 0.306, 0.322])
    ax.axvline(0, **zero)
    ax.axhline(2.5, color="#B7B7B7", lw=0.65)
    ax.set(
        yticks=[5, 4, 3, 2, 1, 0],
        yticklabels=["VS", "DS", "VS \N{MINUS SIGN} DS"] * 2,
        ylim=(-0.55, 5.55),
        xlim=(-0.104, 0.064),
        xticks=[-0.1, -0.05, 0, 0.05],
        xlabel="Native minus pooled (change in r)",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(number))
    for j, change in enumerate(CHANGES):
        ax.text(
            -0.36,
            4 - 3 * j,
            LABELS[j + 1],
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="center",
            weight="bold" if not j else "normal",
            fontsize=9,
        )
        for i, region in enumerate(REGIONS):
            for k, dy in [("P", 0.18), ("U", -0.18)]:
                point(
                    ax,
                    data.loc[region, k, change],
                    k,
                    5 - 3 * j - i + dy,
                    False,
                    hollow=j == 1,
                )
    ax = fig.add_axes([0.665, 0.118, 0.305, 0.322])
    ax.axvline(0, **zero)
    ax.axhline(1.5, color="#B7B7B7", lw=0.65)
    ax.set(
        yticks=[4, 3, 2, 1, 0],
        yticklabels=LABELS + [f"Native \N{MINUS SIGN} {width}" for width in LABELS[1:]],
        ylim=(-0.55, 4.55),
        xlim=(-0.102, 0.215),
        xticks=[-0.1, 0, 0.1, 0.2],
        xlabel="(P \N{MINUS SIGN} U) in VS minus DS",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(number))
    for i, k in enumerate(SCALES + CHANGES):
        if k.endswith("2"):
            ax.get_yticklabels()[i].set_weight("bold")
        point(ax, data.loc["VS-DS", "T", k], "T", 4 - i, False, k.endswith("3"))
    for ax in fig.axes:
        ax.tick_params(width=0.72, length=3, pad=3)
    fig.text(
        0.5,
        0.016,
        "Open symbols: 3 mm pooling, the historical comparison. Bars: pointwise 95% confidence intervals (N = 19).",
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
