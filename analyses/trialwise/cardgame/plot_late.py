"""Figure from the final-pair aggregate tables, without participant records."""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, TEAL, RUST, GRAY = "#122f3d", "#00756e", "#ab4729", "#516779"


def main(folder):
    def get(name):
        return pd.read_csv(folder / f"{name}.tsv", sep="\t")

    v = pd.concat([get(f"{k}_pairs") for k in ["surprise", "habituation", "valuation"]])
    late = (
        v.query("which=='late' and metric=='T' and roi=='VS' and source=='both'")
        .drop_duplicates("spec")
        .set_index("spec")
    )
    rep = get("repetition").set_index("measure")
    regional = (
        get("overlap")
        .query(
            "region=='VS_minus_AH' and comparison=='level' and which=='all' and metric=='T'"
        )
        .set_index("spec")
    )
    check = get("population").query(
        "spec=='original' and which=='all' and roi=='VS_minus_AH'"
    )
    np.testing.assert_allclose(check["mean"].item(), regional.loc["original", "mean"])
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "ytick.color": INK,
            "xtick.color": GRAY,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#ccd6dd",
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(12.7, 8.4))
    fig.text(
        0.044,
        0.939,
        "Which parts of the feedback history matter?",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.044,
        0.888,
        "19 participants    /    Transfer = ACT points aligned with ICT probability minus ACT points aligned with modeled updating",
        color=GRAY,
    )

    def make(rect, title, caption):
        ax = fig.add_axes(rect)
        ax.text(0, 1.18, title, fontsize=13, weight="bold", transform=ax.transAxes)
        ax.text(0, 1.06, caption, fontsize=10, color=GRAY, transform=ax.transAxes)
        ax.axvline(0, color=GRAY, lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.7, color="#dee7eb")
        ax.tick_params(length=0, pad=6)
        return ax

    def draw(ax, rows, labels, feature="mean"):
        for j, (row, c) in enumerate(rows):
            x = row[feature]
            ax.errorbar(
                x,
                j,
                xerr=[[x - row.low], [row.high - x]],
                fmt="o",
                color=c,
                capsize=3,
                lw=1.8,
                ms=6,
            )
        ax.set(
            yticks=range(len(rows)), yticklabels=labels, ylim=(len(rows) - 0.5, -0.5)
        )

    keys = [
        ("original", INK),
        ("signed_error", TEAL),
        ("held", TEAL),
        ("ACT_repeat", RUST),
        ("ICT_repeat", RUST),
        ("remove_S", RUST),
    ]
    labels = [
        "Original",
        "Signed error",
        "Choice weights",
        "ACT repeats",
        "ICT repeats",
        "ICT surprise",
    ]
    ax = make(
        [0.17, 0.55, 0.30, 0.235],
        "A   Final-pair VS order gap",
        "ICT first minus ACT first, scans 3 and 4",
    )
    draw(
        ax,
        [(rep.loc[k] if k in rep.index else late.loc[k], c) for k, c in keys],
        labels,
        "gap",
    )
    ax.set(xlim=(-0.16, 0.86), xticks=[0, 0.2, 0.4, 0.6, 0.8])
    ax = make(
        [0.652, 0.55, 0.305, 0.235],
        "B   Regional difference",
        "VS minus anterior hippocampus, all pairs",
    )
    draw(ax, [(regional.loc[k], c) for k, c in keys], labels)
    ax.set(xlim=(-0.045, 0.26), xticks=[0, 0.05, 0.1, 0.15, 0.2, 0.25])
    ax = make(
        [0.17, 0.154, 0.30, 0.235],
        "C   Mean VS response change",
        "Second minus first run, percent signal",
    )
    r = (
        get("response_change")
        .query("term=='mean' and period=='change'")
        .set_index("task")
    )
    contrast = get("response_checks").set_index("measure").loc["ICT_minus_ACT_change"]
    draw(
        ax,
        [(r.loc["ACT"], TEAL), (r.loc["ICT"], TEAL), (contrast, INK)],
        ["ACT", "ICT", "ICT minus ACT"],
    )
    ax.set(xlim=(-0.85, 0.43), xticks=[-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4])
    ax = make(
        [0.652, 0.154, 0.305, 0.235],
        "D   Matched surprise controls",
        "Gap after adjustment for actual or synthetic surprise",
    )
    z = get("matched").set_index("spec").loc["remove_S"]
    ax.set(
        yticks=[0, 1],
        yticklabels=["Observed", "Simulated"],
        ylim=(1.6, -0.6),
        xlim=(-0.16, 0.86),
        xticks=[0, 0.2, 0.4, 0.6, 0.8],
    )
    ax.errorbar(
        z.actual,
        0,
        xerr=[
            [z.actual - late.loc["remove_S", "low"]],
            [late.loc["remove_S", "high"] - z.actual],
        ],
        fmt="o",
        color=RUST,
        lw=1.8,
        capsize=3,
    )
    ax.errorbar(
        z["mean"],
        1,
        xerr=[[z["mean"] - z.lower], [z.upper - z["mean"]]],
        fmt="s",
        color=GRAY,
        lw=1.8,
        capsize=3,
    )
    fig.text(
        0.045,
        0.064,
        "Lines show 95% intervals. The simulated interval is the central range of 2,000 matched controls, not a confidence interval.",
        color=GRAY,
        fontsize=10,
    )
    fig.text(
        0.045,
        0.035,
        "Teal rows in A and B replace points; rust rows adjust for repeats or surprise. Choice weights are estimated in other participants.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(folder / "late.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
