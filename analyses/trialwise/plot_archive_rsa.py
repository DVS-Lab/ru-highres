"""Plot the matched historical and independent-run comparisons in a private folder."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from feedback import check

REGIONS = ["anterior", "posterior", "dorsal", "ventral"]
LABELS = [
    "Anterior\nhippocampus",
    "Posterior\nhippocampus",
    "Dorsal\nstriatum",
    "Ventral\nstriatum",
]
METHODS = ["level2", "pooled", "separate"]
COLORS = ["#374B6B", "#B14E29", "#007569"]
INK = "#162C3B"


def plot(folder):
    selector = 'model=="letters_other" and mask=="notebook"'
    s = pd.read_csv(folder / "summary.tsv", sep="\t").query(selector)
    df = pd.read_csv(folder / "participants.tsv", sep="\t").query(selector)
    check(len(df) == 19 * 4 * 4 and (s.n == 19).all(), "Expected complete archive")
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    fig.subplots_adjust(left=0.058, right=0.985, bottom=0.225, top=0.72, wspace=0.27)
    fig.text(
        0.02, 0.93, "Figure 3  |  Archived FEAT replay", fontsize=20, fontweight="bold", color=INK
    )
    names = ["Original level two", "Pooled first level", "Independent runs"]
    handles = [
        Line2D([], [], marker="o", linestyle="None", markersize=8, color=c, label=name)
        for c, name in zip(COLORS, names, strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.893),
        ncol=3,
        fontsize=11,
        frameon=False,
        handletextpad=0.15,
        columnspacing=1.5,
    )
    for ax, title in zip(
        axes, ["A    Affective task", "B    Informative task", "C    Dorsal striatum"], strict=True
    ):
        ax.set_title(title, loc="left", fontsize=13, color=INK, weight="bold", pad=16)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1E8E9")
        ax.axhline(0, lw=1, color="#65808B")
        ax.tick_params(length=0, labelsize=10, pad=6, colors=INK)
    for ax, metric in zip(axes[:2], ["act", "ict"], strict=True):
        for j, (method, c) in enumerate(zip(METHODS, COLORS, strict=True)):
            part = s[(s.method == method) & (s.metric == metric)].set_index("roi").loc[REGIONS]
            ax.errorbar(
                np.arange(4) + (j - 1) * 0.19,
                part["mean"],
                yerr=part.hi - part["mean"],
                fmt="o",
                color=c,
                markersize=6,
                elinewidth=1.6,
                capsize=3,
            )
        ax.set(xlim=(-0.5, 3.5), ylim=(-0.068, 0.44))
        ax.set_xticks(range(4), LABELS, fontsize=9.3)
    axes[0].set_ylabel("Within-task minus across-task r", color=INK, fontsize=11)
    ax = axes[2]
    a = df[df.roi == "dorsal"].pivot(index="subject", columns="method", values="difference")[
        METHODS
    ]
    ax.plot(range(3), a.T, color="#9CACB5", alpha=0.65, lw=1, marker="o", markersize=3)
    for i, method in enumerate(METHODS):
        row = s.query('roi=="dorsal" and metric=="difference" and method==@method').iloc[0]
        ax.errorbar(
            i,
            row["mean"],
            yerr=row.hi - row["mean"],
            fmt="o",
            capsize=5,
            elinewidth=2.7,
            color=COLORS[i],
            markersize=9,
            markeredgecolor="white",
        )
        ax.text(
            i,
            -0.082,
            f"{row['mean']:+.4f}",
            ha="center",
            weight="bold",
            color=COLORS[i],
            fontsize=11,
        )
    ax.set(xlim=(-0.42, 2.42), ylim=(-0.09, 0.22))
    ax.set_yticks([-0.05, 0, 0.05, 0.1, 0.15, 0.2])
    ax.set_xticks(range(3), ["Original\nlevel two", "Pooled\nfirst level", "Independent\nruns"])
    ax.set_ylabel("Affective minus informative r", color=INK, fontsize=11)
    fig.text(
        0.02,
        0.081,
        "19 participants   |   Points and archived objective letter bins   |   Notebook masks   |   Mean and unadjusted 95% t interval across participants",
        fontsize=10.5,
        color=INK,
    )
    fig.text(
        0.02,
        0.038,
        "Gray lines connect the same participant. Pooled and independent estimates use identical first-level Z maps. Historical mask alignment is not validated.",
        fontsize=10,
        color="#445D6D",
    )
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"figure3-comparison.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
