"""Private comparison of observed sampling and out-of-person benchmarks."""

from pathlib import Path
import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import pandas as pd


def plot(folder):
    def table(stem):
        return pd.read_csv(folder / (stem + ".tsv"), sep="\t").set_index(
            ["study", "metric"]
        )

    rates, models = table("preference"), table("prediction")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.65))
    fig.subplots_adjust(left=0.228, right=0.975, top=0.64, bottom=0.22, wspace=0.36)
    fig.text(
        0.025,
        0.912,
        "Which deck did people choose?",
        size=20,
        weight="bold",
        color="#192f38",
    )
    fig.text(
        0.025,
        0.839,
        "The highest-ranked option on decisions with a unique winner. Lines are 95% intervals across participants.",
        size=12,
    )
    studies = [
        ("2016   (n = 33)", "original", "#007167"),
        ("Current   (n = 19)", "current", "#ad4318"),
    ]
    labels = [
        "Gain in quiz accuracy",
        "Less quiz uncertainty",
        "Learning deck probabilities",
        "Chance of a new letter",
        "Fewest displays so far",
    ]
    terms = ["evsi", "quiz_bits", "eig", "novel", "least"]
    for ax, j in zip(axes, range(2), strict=True):
        ax.set_title(
            ["A    Observed choices", "B    Above baseline prediction"][j],
            loc="left",
            pad=14,
            fontsize=13,
            color="#192f38",
            weight="bold",
        )
        ax.axvline([100 / 3, 0][j], ls="--", lw=1, color="#4f616d")
        for i, (_, study, color) in enumerate(studies):
            for row, key in enumerate(terms):
                y = row + (i - 0.5) * 0.32
                if j == 0:
                    a = rates.loc[(study, key + "_top")]
                else:
                    metric = {
                        "evsi": "top_residual",
                        "least": "least_vs_habit",
                        "novel": "novel_vs_habit",
                    }.get(key, key + "_vs_baseline")
                    a = models.loc[(study, metric)]
                ax.plot([a.low * 100, a.high * 100], [y, y], lw=2, color=color)
                ax.plot(a["mean"] * 100, y, "o" if i == 0 else "s", ms=6, color=color)
        ax.grid(axis="x", color="#e0e7e8")
        ax.set_axisbelow(True)
        ax.set(
            ylim=(4.5, -0.5),
            xlim=[(24, 49), (-6, 18)][j],
            yticks=range(5),
            yticklabels=labels if j == 0 else [],
            xlabel=[
                "Percent chosen   /   dashed = 1 in 3",
                "Percentage points   /   dashed = no difference",
            ][j],
        )
        ax.tick_params(length=0, pad=8, labelsize=10.5, colors="#243d45")
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    fig.legend(
        [
            Line2D([], [], color=c, marker=m, lw=0, markersize=8)
            for (_, _, c), m in zip(studies, ["o", "s"], strict=True)
        ],
        [s[0] for s in studies],
        ncol=2,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.012, 0.715),
    )
    fig.text(
        0.025,
        0.07,
        "Predictions use other participants and the tested person's previous observations. Models control for habits, exposure and novelty.",
        size=10,
    )
    fig.text(
        0.025,
        0.032,
        "The last two rows use habits and recency only because the full baseline already includes novelty and the least-sampled indicator.",
        size=10,
    )
    with (folder / "deck_value.png").open("xb") as f:
        fig.savefig(f, dpi=150, format="png")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    plot(cli.parse_args().folder)
