"""Private aggregate checks, not publication figures."""

import matplotlib.pyplot as plt
import numpy as np
from value_data import OUT
from manuscript_stats import tsv


def main():
    root = OUT / "export"
    d = tsv(root / "new_person.tsv")
    v = tsv(root / "linear_svm.tsv")
    labels = {
        "joint": "Combined",
        "striatum": "Striatum",
        "hippocampus": "Hippocampus",
        "ventral": "Ventral striatum",
        "anterior": "Anterior hippocampus",
        "dorsal": "Dorsal striatum",
        "posterior": "Posterior hippocampus",
        "visual": "Visual control",
    }
    rows = list(labels)
    y = np.arange(len(rows))[::-1]
    panels = [
        ("GN", "auc", "Gain vs neutral", "CardGame AUC"),
        ("GN", "points", "Gain vs neutral to ACT", "Partial r with points"),
        ("GN", "points-U", "ACT minus ICT", "Points minus updating (r)"),
        ("GL", "auc", "Gain vs loss", "CardGame AUC"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 6.2), sharey=True)
    for ax, (model, term, title, xlabel) in zip(axes, panels):
        a = d[(d.bank == "GLS") & (d.term == term) & (d.model == model)]
        b = v[(v["mode"] == "adjusted") & (v.term == term) & (v.model == model)]
        center = 0.5 if term == "auc" else 0
        ax.axvline(center, lw=1, color="#87939c", ls="--")
        for name, color, dy, frame in [
            ("Spatial template", "#007974", 0.22, a[a.feature == "pattern"]),
            ("Linear SVM", "#994580", 0, b),
            ("Regional mean", "#b1550c", -0.22, a[a.feature == "mean"]),
        ]:
            table = frame.set_index("roi").loc[rows]
            if not table.n.eq(19).all() or not np.isfinite(table["mean"]).all():
                raise ValueError("Incomplete bank")
            x = table["mean"]
            ax.errorbar(
                x,
                y + dy,
                xerr=[x - table.low, table.high - x],
                fmt="o",
                ms=4,
                color=color,
                elinewidth=1.25,
                label=name,
            )
        ax.set_title(title, fontsize=11, weight="bold", pad=12)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(y, list(labels.values()))
        ax.axhline(6.5, lw=0.65, color="#c8d0d3")
    for pair in [[0, 3], [1, 2]]:
        limits = np.array([axes[i].get_xlim() for i in pair])
        for j in pair:
            axes[j].set_xlim(limits[:, 0].min(), limits[:, 1].max())
    fig.subplots_adjust(left=0.16, right=0.98, top=0.78, bottom=0.19, wspace=0.15)
    fig.text(0.025, 0.93, "Prediction in a new participant", size=17, weight="bold")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.98),
        frameon=False,
    )
    fig.text(
        0.025,
        0.868,
        "Each test person was excluded from training. All 19 contribute to each estimate. CardGame uses gap-aware GLS; ACT and ICT use FILM.",
        size=10,
    )
    fig.text(
        0.025,
        0.045,
        "Points show equal-person means. Bars: approximate 95% intervals from participant deletion and full refitting. Exploratory comparisons; not simultaneous intervals.",
        size=9,
    )
    fig.savefig(root / "new_person.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
