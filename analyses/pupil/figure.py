"""Aggregate exploratory figure from private response outputs."""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(directory):
    stats = json.loads((directory / "results.json").read_text())
    effects = pd.read_csv(directory / "effects.tsv", sep="\t", index_col=0)
    ink = "#193544"
    colors = ["#A34126", "#007568"]
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.24, top=0.72, wspace=0.36)
    fig.text(0.035, 0.9, "Pupil response to feedback", weight="bold", size=20)
    fig.text(
        0.035,
        0.835,
        "Change from the 0.5 s baseline to 0.5-2.5 s after feedback   /   Exploratory alignment",
        size=11,
    )
    for ax in (a, b):
        ax.axhline(0, color=ink, lw=0.85)
        ax.grid(axis="y", color="#dce5e6")
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    a.set_title("Reward size", loc="left", pad=14, weight="bold")
    vals = stats["affective"]["point_means"]
    means = [v["mean"] for v in vals.values()]
    a.errorbar(
        range(1, 5),
        means,
        yerr=[v["ci"][1] - v["mean"] for v in vals.values()],
        color=colors[0],
        marker="o",
        ms=7,
        capsize=5,
        lw=1.7,
    )
    a.set(xticks=range(1, 5), xlim=(0.6, 4.4), ylabel="Pupil change (%)", xlabel="Points awarded")
    b.set_title("Adjusted slopes", loc="left", pad=14, weight="bold")
    for i, (key, color) in enumerate(zip(["affective", "informative"], colors, strict=True)):
        x = effects[key].dropna().sort_values()
        b.scatter(i + np.linspace(-0.24, -0.035, len(x)), x, color=color, alpha=0.75, s=32)
        v = stats[key]["models"]["primary"]
        b.errorbar(
            i + 0.12,
            v["mean"],
            yerr=v["ci"][1] - v["mean"],
            color=ink,
            marker="D",
            ms=6,
            capsize=5,
            lw=2,
        )
    b.set(
        xticks=[0, 1],
        xticklabels=[
            f"Points (n={effects.affective.count()})",
            f"Evidence shift (n={effects.informative.count()})",
        ],
        xlim=(-0.48, 1.48),
        ylabel="Pupil change (pp per predictor SD)",
    )
    fig.text(
        0.035,
        0.074,
        "Left: unadjusted means.   Right: one dot per participant, diamond for group mean.   Bars: descriptive 95% t intervals.",
        size=10,
    )
    fig.text(
        0.035,
        0.025,
        f"Both tasks: n={len(effects.dropna())}. Evidence shift is modeled, not observed bonus performance.",
        size=10,
    )
    fig.savefig(directory / "pupil-feedback.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(**vars(parser.parse_args()))
