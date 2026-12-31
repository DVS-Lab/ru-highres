"""Private diagnostic figure from aggregate persistence tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def panel(ax, title, records, limits):
    ax.set_title(
        title, loc="left", pad=15, fontsize=13, fontweight="bold", color="#162e39"
    )
    ax.axvline(0, ls="--", lw=1, color="#64707a")
    for j, (label, row, color) in enumerate(records):
        x = 100 * row.get("difference", row.get("mean"))
        ax.plot([row.low * 100, row.high * 100], [j, j], lw=2.2, color=color)
        ax.plot(x, j, "o", color=color, ms=7)
        ax.text(
            1.025,
            j,
            f"{x:+.1f}",
            va="center",
            transform=ax.get_yaxis_transform(),
            color=color,
            fontweight="bold",
        )
    ax.set(
        yticks=range(len(records)),
        yticklabels=[row[0] for row in records],
        ylim=(len(records) - 0.4, -0.6),
        xlim=limits,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8eb")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors="#324854")


def plot(folder):
    s = (
        pd.read_csv(folder / "slopes.tsv", sep="\t")
        .query("task=='ICT'")
        .set_index(["study", "metric"])
    )
    g = pd.read_csv(folder / "gaps.tsv", sep="\t").set_index("metric")
    old, now, diff = "#19695c", "#aa4225", "#345798"
    left = [
        (label, s.loc[(study, key)], old if study == "original" else now)
        for label, study, key in [
            ("2016: all shown", "original", "adjusted"),
            ("2016: deck stayed put", "original", "fixed"),
            ("2016: deck moved", "original", "moved"),
            ("2016: after shown", "original", "after_shown"),
            ("2016: after withheld", "original", "after_omission"),
            ("Current: always fixed", "current", "adjusted"),
            ("Current: masked history", "current", "thinned"),
        ]
    ]
    right = [
        (label, g.loc[key], diff)
        for label, key in [
            ("Full comparison", "adjusted"),
            ("After shown only", "after_shown"),
            ("First 12 per deck", "first_twelve"),
            ("2016 letter mix", "earlier_mix"),
            ("Control nominal odds", "probability_levels"),
            ("Same deck and letter", "cell_within_refit"),
            ("Control familiarity", "familiarity_adjusted"),
        ]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6))
    fig.subplots_adjust(left=0.19, right=0.94, wspace=0.96, top=0.74, bottom=0.2)
    fig.text(
        0.025,
        0.914,
        "Surprise and repeating the same deck",
        fontsize=20,
        fontweight="bold",
        color="#162e39",
    )
    fig.text(
        0.026,
        0.848,
        "Change in next-choice probability, in percentage points per person-specific SD of surprise (95% CI).",
        fontsize=12,
    )
    panel(axes[0], "A    Within each study", left, (-10, 15))
    panel(axes[1], "B    Current minus 2016", right, (-15, 10))
    fig.text(
        0.026,
        0.072,
        "2016: 33 participants. Current: 19. A stable position in 2016 was temporary. Masking changes the scored history, not choices.",
        fontsize=10,
    )
    fig.text(
        0.026,
        0.032,
        "All comparisons are exploratory. After shown / withheld refers to the trial before the scored letter.",
        fontsize=10,
    )
    with (folder / "persistence.png").open("xb") as file:
        fig.savefig(file, dpi=170, format="png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
