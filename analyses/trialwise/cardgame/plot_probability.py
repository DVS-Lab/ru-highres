"""Render the probability comparison from aggregate transfer and rank checks."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd


def panel(ax, rows, labels, ref, title, limits, xlabel, colors):
    ax.axvline(ref, color="#566776", lw=1, ls="--")
    ax.grid(axis="x", color="#e6e9ec")
    ax.set_axisbelow(True)
    for y, (row, color) in enumerate(zip(rows, colors, strict=True)):
        ax.plot([row.low, row.high], [y, y], color=color, lw=2)
        ax.scatter(row["mean"], y, color=color, s=47, zorder=3)
    ax.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        ylim=(len(rows) - 0.5, -0.5),
        xlim=limits,
        xlabel=xlabel,
    )
    ax.tick_params(length=0, pad=6)
    ax.set_title(title, loc="left", pad=13, weight="bold", fontsize=12)
    ax.spines[:].set_visible(False)


def main(folder):
    d = pd.read_csv(folder / "transfer.tsv", sep="\t")
    d = d[(d.roi == "regional") & (d.spec == "both")].set_index(
        "target", verify_integrity=True
    )
    r = pd.read_csv(folder / "rank_checks.tsv", sep="\t")
    r = r[r.measure == "regional"].set_index(["label", "case"], verify_integrity=True)
    n = d.n.unique().item()
    if not r.n.eq(n).all():
        raise ValueError("Different samples for regional estimates and ranks")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.72, bottom=0.24, wspace=0.72)
    fig.text(
        0.025,
        0.93,
        "Do experienced frequencies explain the regional effect better?",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.025,
        0.86,
        f"ACT points and ICT feedback   /   {n} participants   /   Means and 95% confidence intervals",
        color="#475768",
    )
    p, q, e = "#485869", "#00796d", "#96521b"
    panel(
        axes[0],
        [
            d.loc[k]
            for k in ["P_minus_U", "Q_minus_U", "E_minus_U", "Q_minus_P", "E_minus_P"]
        ],
        ["Schedule (P)", "Smoothed (Q)", "Observed (E)", "Q minus P", "E minus P"],
        0,
        "A   VS minus anterior hippocampus",
        (-0.125, 0.35),
        "Regional contrast (correlation units)",
        [p, q, e, q, e],
    )
    panel(
        axes[1],
        [r.loc[k, c] for k in ["Q", "E"] for c in ["agree", "opposed"]],
        ["P and Q agree", "P and Q conflict", "P and E agree", "P and E conflict"],
        0.5,
        "B   Same-deck letter rankings",
        (0.43, 0.57),
        "Concordance with experience",
        [q, q, e, e],
    )
    axes[1].xaxis.set_major_formatter(PercentFormatter(1, 0))
    axes[1].set_xticks([0.44, 0.47, 0.5, 0.53, 0.56])
    fig.text(
        0.025,
        0.06,
        "A: First three rows subtract transfer to updating.   B: Ranks use ACT training only. Dashed lines mark zero and chance.",
        fontsize=10,
    )
    fig.savefig(folder / "probability.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
