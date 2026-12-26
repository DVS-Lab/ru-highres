"""Analysis-review figure from group summaries, separate from manuscript artwork."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def panel(ax, title, data, names, labels, limits, xlabel):
    z = data.loc[names]
    ax.axvline(0, color="#6b7880", ls="--", lw=1)
    for j, row in enumerate(z.itertuples()):
        color = ("#006e68", "#a64a20", "#273958")[j]
        ax.plot([row.low, row.high], [j, j], lw=2, color=color)
        ax.scatter(row.mean, j, marker="D" if j == 2 else "o", s=49, c=color, zorder=3)
        ax.text(
            0.99,
            j,
            f"{row.mean:+.3f}",
            ha="right",
            va="center",
            color=color,
            transform=ax.get_yaxis_transform(),
            weight="bold",
            fontsize=10,
        )
    ax.set(
        ylim=(2.5, -0.5),
        yticks=np.arange(3),
        yticklabels=labels,
        xlim=limits,
        xlabel=xlabel,
    )
    ax.set_title(title, loc="left", fontsize=12, pad=10, weight="bold")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e3e8ed")


def main(folder):
    raw = pd.read_csv(folder / "striatum.tsv", sep="\t")
    d = raw[(raw["sample"] == "main") & (raw.run == "both")]
    assert d.n.unique().tolist() == [19]

    def block(k):
        return d[d.method == k].set_index("contrast", verify_integrity=True)

    plt.rcParams.update({"font.size": 10, "text.color": "#203144", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    fig.subplots_adjust(left=0.108, right=0.978, bottom=0.28, top=0.66, wspace=0.31)
    fig.text(
        0.025,
        0.908,
        "Ventral minus dorsal striatum across the two games",
        size=17,
        weight="bold",
    )
    fig.text(
        0.025,
        0.824,
        "19 participants   /   Paired differences with 95% intervals   /   Positive values favor ventral striatum",
        size=11,
    )
    names = ["ACT_gap", "ICT_gap", "interaction"]
    for i, (method, title) in enumerate(
        [
            ("ar", "A   Adjusted slopes"),
            ("film", "B   FILM slopes"),
            ("mean", "C   Mean feedback"),
        ]
    ):
        panel(
            axes[i],
            title,
            block(method),
            names,
            ["ACT", "ICT", "ACT minus ICT"] if not i else ["", "", ""],
            (-0.24, 0.50) if method == "mean" else (-0.23, 0.44),
            "Signal percentage points"
            if method == "mean"
            else "Signal percentage points per SD",
        )
        axes[i].set_xticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3])
    fig.text(
        0.025,
        0.10,
        "A and B: ACT point magnitude and ICT modeled letter expectedness. C: average task responses relative to the implicit baseline.",
        fontsize=10,
    )
    fig.text(
        0.025,
        0.048,
        "Diamonds show the region-by-task interaction. The 17-person monetary gain-minus-loss contrast is a separate comparison.",
        fontsize=10,
    )
    for ext in ("png", "pdf"):
        fig.savefig(folder / ("striatum." + ext), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
