"""Draw A3 from the four aggregate tables only."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#1d3040"
TEAL = "#08786d"
CLAY = "#ac4d20"
BLUE = "#36599d"


def draw(ax, d, y, color, label=None, marker="o"):
    v = d["mean"].to_numpy()
    err = np.stack([v - d.low, d.high - v])
    ax.errorbar(
        v, y, xerr=err, fmt=marker, ms=6, capsize=2, lw=1.7, color=color, label=label
    )


def style(ax, labels, title, xlabel, limits):
    ax.set(
        yticks=np.arange(len(labels)),
        yticklabels=labels,
        ylim=(len(labels) - 0.5, -0.5),
        xlim=limits,
        xlabel=xlabel,
    )
    ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=12)
    ax.grid(axis="x", color="#e7ebee")
    ax.set_axisbelow(True)
    ax.axvline(0, ls="--", color="#607180", lw=1)


def main(root):
    def table(k):
        return pd.read_csv(root / (k + ".tsv"), sep="\t")

    m = table("money").set_index("region")
    r = table("reliability").set_index("metric")
    v = table("comparison").query("run=='both'")
    check = v.n.unique().item()
    assert m.n.eq(check).all() and r.n.eq(check).all()
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "ytick.major.size": 0,
            "xtick.major.size": 0,
            "pdf.fonttype": 42,
        }
    )
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(
        left=0.13, right=0.965, top=0.81, bottom=0.17, wspace=0.47, hspace=0.70
    )
    fig.text(
        0.035,
        0.94,
        "Does monetary feedback identify more responsive VS voxels?",
        size=18,
        weight="bold",
    )
    fig.text(
        0.035,
        0.895,
        f"{check} participants   /   Top third by CardGame gain minus loss   /   Means and 95% intervals",
        size=12,
    )
    labels = ["VS", "DS", "AH", "PH", "V1/V2"]
    draw(
        a,
        m.loc[["ventral", "dorsal", "anterior", "posterior", "V1V2"]],
        np.arange(5),
        TEAL,
    )
    style(
        a,
        labels,
        "A   Monetary gain minus loss",
        "Signal percentage points",
        (-0.85, 1.2),
    )
    draw(b, r.loc[["held", "validation"]], [0, 1], BLUE)
    style(
        b,
        ["Selected", "Selected\nminus full"],
        "B   Validation on the other CardGame run",
        "Signal percentage points",
        (-0.35, 1.5),
    )
    names = ["points", "expectedness"]
    labels = ["Points", "Expectedness"]
    for j, (mask, name, color) in enumerate(
        [
            ("anatomical", "Full anatomical VS", TEAL),
            ("localized", "Selected voxels", CLAY),
        ]
    ):
        t = v[(v["mask"] == mask) & (v.method == "ar")].set_index("target")
        draw(
            c, t.loc[names], np.arange(2) + (j - 0.5) * 0.34, color, name, ["o", "s"][j]
        )
    style(
        c,
        labels,
        "C   Adjusted main-task slopes",
        "Signal percentage points per SD",
        (-0.075, 0.36),
    )
    for j, (k, name, color) in enumerate(
        [("ar", "ROI time series", BLUE), ("film", "FILM trial maps", CLAY)]
    ):
        t = v[(v["mask"] == "gain") & (v.method == k)].set_index("target")
        draw(
            d, t.loc[names], np.arange(2) + (j - 0.5) * 0.34, color, name, ["o", "s"][j]
        )
    style(
        d,
        labels,
        "D   Selected minus full VS",
        "Paired slope difference per SD",
        (-0.105, 0.105),
    )
    d.set_xticks(np.linspace(-0.1, 0.1, 5))
    c.set_xticks([0, 0.1, 0.2, 0.3])
    for ax in (c, d):
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.25),
            ncol=2,
            frameon=False,
            fontsize=9,
        )
    fig.text(
        0.035,
        0.038,
        "VS / DS: ventral / dorsal striatum.   AH / PH: anterior / posterior hippocampus.   Expectedness is the model observer's log probability.",
        fontsize=10,
    )
    for ext in ("png", "pdf"):
        fig.savefig(root / ("localizer." + ext), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
