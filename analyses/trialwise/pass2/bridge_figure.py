"""Render the aggregate-only transfer and stability diagnostic."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEAL = "#006E69"
ORANGE = "#AB451C"
INDIGO = "#333F87"
INK = "#202D38"


def draw(ax, rows, title, limits, ticks, caption):
    ax.axvline(0, color="#9ca9af", lw=1)
    y = np.arange(len(rows))[::-1]
    for h, (_, row, color) in zip(y, rows, strict=True):
        low, value, high = row[["low", "mean", "high"]].to_numpy(float)
        marker = ax.errorbar(
            value,
            h,
            xerr=[[value - low], [high - value]],
            fmt="o",
            color=color,
            lw=2.1,
            capsize=3,
            markersize=6,
        )
        np.testing.assert_allclose(marker.lines[0].get_xdata().astype(float), value)
        np.testing.assert_allclose(
            marker.lines[2][0].get_segments()[0][:, 0], [low, high]
        )
        ax.text(
            1.035,
            h,
            f"{value:+.3f}",
            transform=ax.get_yaxis_transform(),
            color=color,
            fontsize=10,
            va="center",
            ha="left",
            fontweight="bold",
        )
    ax.set(
        yticks=y,
        yticklabels=[r[0] for r in rows],
        xticks=ticks,
        xlim=limits,
        ylim=(-0.58, len(y) - 0.42),
    )
    ax.set_xlabel(caption, color=INK, labelpad=6)
    ax.set_title(title, loc="left", pad=13, fontweight="bold", fontsize=13, color=INK)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", lw=0.5, alpha=0.25)
    ax.tick_params(length=0, pad=7, colors=INK)


def figure(root):
    def table(name):
        return pd.read_csv(root / "tables" / (name + ".tsv"), sep="\t")

    b = table("bridge").set_index("metric", verify_integrity=True)
    t = table("timing").set_index(["method", "metric"], verify_integrity=True)
    m = (
        table("meaning")
        .query("train=='both' and roi=='difference'")
        .set_index(["family", "target"], verify_integrity=True)
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    fig.subplots_adjust(
        left=0.175, bottom=0.15, right=0.925, top=0.825, hspace=0.62, wspace=0.83
    )
    fig.text(
        0.044,
        0.944,
        "Does the point-to-letter pattern persist across runs?",
        color=INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.044,
        0.899,
        "Ventral striatum (VS) and anterior hippocampus (AH)   |   19 participants   |   Means and pointwise 95% intervals",
        color=INK,
        fontsize=12,
    )
    draw(
        axes[0, 0],
        [
            (label, b.loc[name], color)
            for label, name, color in [
                ("VS: points to probability", "ventral_prob", TEAL),
                ("VS: points to updating", "ventral_shift", TEAL),
                ("AH: points to probability", "anterior_prob", ORANGE),
                ("AH: points to updating", "anterior_shift", ORANGE),
            ]
        ],
        "A    The four original components",
        (-0.125, 0.125),
        [-0.1, -0.05, 0, 0.05, 0.1],
        "Bidirectional partial correlation",
    )
    draw(
        axes[0, 1],
        [
            (label, t.loc["ridge", name], color)
            for label, name, color in [
                ("Within games", "within", INK),
                ("Across: all run pairs", "cross", INDIGO),
                ("Across: same half", "same", TEAL),
                ("Across: opposite halves", "opposing", ORANGE),
            ]
        ],
        "B    Matched comparison",
        (-0.08, 0.125),
        [-0.05, 0, 0.05, 0.1],
        "Mean r, with AH sign reversed only across games",
    )
    draw(
        axes[1, 0],
        [
            (label, m.loc["ACT", name], INDIGO)
            for label, name in [
                ("Point magnitude", "points"),
                ("Signed error", "RPE"),
                ("Absolute error", "unsigned_RPE"),
                ("Point expectedness", "prior"),
            ]
        ],
        "C    What varies with points?",
        (-0.10, 0.16),
        [-0.1, -0.05, 0, 0.05, 0.1, 0.15],
        "VS minus AH, holding the letter axis fixed",
    )
    draw(
        axes[1, 1],
        [
            (label, m.loc["ICT", name], INDIGO)
            for label, name in [
                ("Programmed probability", "probability"),
                ("Smaller belief shift", "negative_shift"),
                ("Observer forecast", "prior"),
                ("Recent repetition", "recent"),
                ("Bonus accuracy change", "utility_change"),
            ]
        ],
        "D    What varies with letters?",
        (-0.06, 0.18),
        [-0.05, 0, 0.05, 0.1, 0.15],
        "VS minus AH, holding point magnitude fixed",
    )
    fig.text(
        0.044,
        0.052,
        "Letter axis: standardized programmed probability minus standardized unsigned belief shift, normalized within run. All scores use separate runs.",
        fontsize=10,
        color=INK,
    )
    fig.text(
        0.044,
        0.026,
        "Each session half contains one run of each game. Opposite-half scores omit both same-half pairs. These are exploratory comparisons in the same sample.",
        fontsize=10,
        color=INK,
    )
    for ext in ("png", "pdf"):
        fig.savefig(root / f"transfer-check.{ext}", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    figure(parser.parse_args().root)
