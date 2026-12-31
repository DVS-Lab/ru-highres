"""Private aggregate figure for the signed quiz uncertainty analysis."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


def plot(folder):
    data = pd.read_csv(folder / "estimates.tsv", sep="\t").set_index(
        ["readout", "roi", "term"]
    )
    gradient = pd.read_csv(folder / "gradient.tsv", sep="\t").set_index(
        ["metric", "term"]
    )
    fig = plt.figure(figsize=(12, 8.4))
    fig.text(
        0.035,
        0.938,
        "ACT point magnitude and informative feedback",
        weight="bold",
        size=20,
        color="#162c37",
    )
    fig.text(
        0.035,
        0.889,
        "Bidirectional transfer of spatial patterns across tasks. Points are participant means with 95% confidence intervals.",
        size=11,
    )
    terms = [
        ("Q", "Quiz uncertainty reduction", "#10766e", "o"),
        ("S", "Surprise", "#b44520", "s"),
        ("U", "Unsigned belief updating", "#495aa4", "^"),
    ]
    fig.legend(
        [Line2D([], [], color=c, lw=2, marker=m, ms=6) for _, _, c, m in terms],
        [label for _, label, _, _ in terms],
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.025, 0.865),
        frameon=False,
        fontsize=11,
    )

    def axes(ax, title, labels, xlim, xlabel):
        ax.set_title(
            title, weight="bold", color="#142d37", fontsize=12, loc="left", pad=12
        )
        ax.set(
            xlim=xlim,
            ylim=(len(labels) - 0.48, -0.52),
            yticks=range(len(labels)),
            yticklabels=labels,
        )
        ax.axvline(0, color="#697781", lw=0.9, ls="--")
        ax.grid(axis="x", color="#dce6e8", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel, fontsize=10, labelpad=6)
        ax.tick_params(length=0, pad=6, labelsize=10)
        ax.spines[:].set_visible(False)

    def point(ax, r, y, color, shape):
        ax.plot([r.low, r.high], [y, y], lw=2, color=color)
        ax.plot(r["mean"], y, marker=shape, ms=6, color=color)

    regions = ["ventral", "dorsal", "anterior", "posterior"]
    names = [
        "Ventral striatum",
        "Dorsal striatum",
        "Anterior hippocampus",
        "Posterior hippocampus",
    ]
    for i, tag in enumerate(["", "_core"]):
        ax = fig.add_axes([0.20 + 0.418 * i, 0.46, 0.345, 0.297])
        axes(
            ax,
            ["A   Each measure separately", "B   After adjusting for the other two"][i],
            names if not i else [""] * 4,
            (-0.12, 0.12),
            "Mean held-run correlation",
        )
        for j, key in enumerate(regions):
            for k, (term, _, c, m) in enumerate(terms):
                point(
                    ax,
                    data.loc[("transfer", key, term + tag)],
                    j + (k - 1) * 0.23,
                    c,
                    m,
                )
    ax = fig.add_axes([0.28, 0.13, 0.675, 0.196])
    labels = [
        "Standard controls",
        "Add surprise and updating",
        "Also add programmed probability",
        "Full history controls",
    ]
    axes(
        ax,
        "C   Mean feedback response: posterior minus anterior hippocampus",
        labels,
        (-0.08, 0.18),
        "Difference in correlations with uncertainty reduction",
    )
    for j, term in enumerate(["Q", "Q_core", "Q_net", "Q_history"]):
        point(ax, gradient.loc[("correlation", term)], j, terms[0][2], "o")
    fig.text(
        0.035,
        0.026,
        "N = 19 throughout. Positive uncertainty reduction means the observed letter made bonus answers more certain. Panel C is exploratory.",
        fontsize=10,
    )
    with (folder / "quiz_roi.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    plot(cli.parse_args().folder)
