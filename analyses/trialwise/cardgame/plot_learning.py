"""Aggregate order and history diagnostic; no participant inputs."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK, TEAL, ORANGE, GRAY = "#142e3a", "#006f70", "#ab4624", "#536675"


def main(out):
    def get(key):
        return pd.read_csv(out / f"{key}.tsv", sep="\t")

    pairs = (
        get("pairs")
        .query("metric=='VS' and direction=='both' and spec=='pair'")
        .set_index("pair")
    )
    links = get("links").query("metric=='VS' and spec=='original'").set_index("measure")
    gap = get("history").query("roi=='VS' and group=='gap'").set_index("metric")
    neural = (
        get("neural_order").query("metric=='VS' and group=='all'").set_index("spec")
    )
    np.testing.assert_allclose(pairs.delta.mean(), neural.loc["original", "difference"])
    np.testing.assert_allclose(pairs.loc[34, "delta"], gap.loc["P_minus_U", "observed"])
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "ytick.color": INK,
            "xtick.color": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#c4d1d6",
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(12.4, 8.4))
    fig.text(
        0.045,
        0.94,
        "Deck learning and the ventral striatal order difference",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.045,
        0.893,
        "19 participants   /   VS transfer = alignment of ACT points with ICT probability minus alignment with modeled updating",
        fontsize=11,
        color=GRAY,
    )

    def axes(rect, title, caption, xlabel):
        ax = fig.add_axes(rect)
        ax.text(0, 1.26, title, transform=ax.transAxes, fontsize=13, weight="bold")
        ax.text(0, 1.095, caption, transform=ax.transAxes, fontsize=10, color=GRAY)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.7, color="#e2eaed")
        ax.axvline(0, color=GRAY, lw=1)
        ax.tick_params(length=0, pad=7)
        ax.set_xlabel(xlabel, labelpad=8, fontsize=10)
        return ax

    def error(ax, y, v, low, high, c, marker="o"):
        ax.errorbar(
            v,
            y,
            xerr=[[v - low], [high - v]],
            fmt=marker,
            ms=6,
            color=c,
            capsize=3,
            lw=1.8,
        )

    ax = axes(
        [0.156, 0.565, 0.306, 0.196],
        "A   First-run learning measures",
        "Order-adjusted estimates and 95% HC3 intervals",
        "Change in VS transfer per SD",
    )
    ix = ["evidence1", "sampling1", "key1", "letter1"]
    for y, k in enumerate(ix):
        r = links.loc[k]
        error(ax, y, r.slope, r.low, r.high, TEAL if y < 2 else GRAY)
    ax.set(
        xlim=(-0.09, 0.09),
        xticks=[-0.08, -0.04, 0, 0.04, 0.08],
        ylim=(3.6, -0.6),
        yticks=range(4),
        yticklabels=[
            "Deck fidelity",
            "Sampling value",
            "Modeled accuracy",
            "Choice prediction",
        ],
    )
    ax = axes(
        [0.631, 0.565, 0.318, 0.196],
        "B   VS order difference",
        "ICT first minus ACT first; 95% intervals",
        "Difference in VS transfer",
    )
    att = get("attenuation").query("spec=='original'").set_index("measure")
    v = neural.loc["original"]
    error(ax, 0, v.difference, v.welch_low, v.welch_high, INK)
    for y, k in enumerate(["evidence1", "sampling1", "joint"], 1):
        r = att.loc[k]
        error(ax, y, r.adjusted, r.low, r.high, TEAL)
    ax.set(
        xlim=(-0.05, 0.33),
        xticks=[0, 0.1, 0.2, 0.3],
        ylim=(3.6, -0.6),
        yticks=range(4),
        yticklabels=["Unadjusted", "Deck fidelity", "Sampling value", "Both"],
    )
    ax = axes(
        [0.156, 0.167, 0.306, 0.196],
        "C   Physical scan pairs",
        "Group means and 95% intervals, both directions",
        "VS transfer",
    )
    ax.axhspan(1.55, 2.45, color="#ebf4f2", zorder=-1)
    for y, k in enumerate([12, 23, 34, 14]):
        r = pairs.loc[k]
        for d, s, c in [(-0.14, "ict", TEAL), (0.14, "act", ORANGE)]:
            error(
                ax,
                y + d,
                r[s + "_first"],
                r[s + "_low"],
                r[s + "_high"],
                c,
                "o" if d < 0 else "s",
            )
    ax.set(
        ylim=(3.6, -0.6),
        yticks=range(4),
        yticklabels=["1 and 2", "2 and 3", "3 and 4", "1 and 4"],
        xlim=(-0.45, 0.76),
        xticks=[-0.4, -0.2, 0, 0.2, 0.4, 0.6],
    )
    ax.legend(
        handles=[
            Line2D([], [], color=c, ls="none", marker=m, label=k)
            for c, m, k in [
                (TEAL, "o", "ICT first (8)"),
                (ORANGE, "s", "ACT first (11)"),
            ]
        ],
        frameon=False,
        ncol=2,
        fontsize=10,
        bbox_to_anchor=(0.5, -0.35),
        loc="upper center",
    )
    ax = axes(
        [0.631, 0.167, 0.318, 0.196],
        "D   Final pair: history replay",
        "2,000 earlier letter histories; later scans held fixed",
        "ICT-first minus ACT-first difference",
    )
    for y, k in enumerate(["P_minus_U", "forecast"]):
        r = gap.loc[k]
        error(ax, y + 0.10, r.replay, r.replay_low, r.replay_high, GRAY)
        ax.plot(r.observed, y - 0.10, "D", color=ORANGE, ms=7)
    ax.set(
        xlim=(0, 0.67),
        ylim=(1.55, -0.55),
        yticks=[0, 1],
        yticklabels=["VS transfer", "Points vs forecast"],
        xticks=[0, 0.2, 0.4, 0.6],
    )
    ax.legend(
        handles=[
            Line2D([], [], color=ORANGE, marker="D", ls="none", label="Observed"),
            Line2D([], [], color=GRAY, marker="o", label="Replay mean and central 95%"),
        ],
        frameon=False,
        ncol=2,
        fontsize=9.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.35),
    )
    fig.text(
        0.045,
        0.016,
        "Exploratory analysis. Deck fidelity and accuracy describe an observer model, not participant reports. Panels C and D are follow-up diagnostics.",
        fontsize=9.3,
        color=GRAY,
    )
    fig.savefig(out / "learning.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
