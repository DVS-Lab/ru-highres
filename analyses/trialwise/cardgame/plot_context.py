"""Aggregate main-task transfer diagnostics, never participant-level displays."""

from pathlib import Path
import os
import matplotlib.pyplot as plt
from manuscript_stats import tsv

INK = "#19374a"
ACT = "#087a71"
ICT = "#a34622"


def panel(ax, title, entries, xlim):
    ax.axvline(0, ls="--", lw=1, color="#89979c")
    for i, (label, row, color) in enumerate(entries):
        a, b, m = row["low"], row["high"], row["mean"]
        ax.errorbar(
            m, i, xerr=[[m - a], [b - m]], fmt="o", capsize=3, color=color, ms=6, lw=1.8
        )
    ax.set_yticks(range(len(entries)), [e[0] for e in entries])
    ax.set_ylim(len(entries) - 0.42, -0.58)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlim(xlim)
    ax.set_title(title, loc="left", fontsize=13, pad=12, weight="bold", color=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.14)


def main():
    out = Path(os.environ["O"]) / "export"

    def get(table):
        return tsv(out / f"{table}.tsv")

    d = get("main_order").set_index(["spec", "metric", "group"])

    def row(k="original", m="D", g="all"):
        return d.loc[k, m, g]

    def ref(table, tag):
        return get(table).query("metric=='D' and group=='all' and spec==@tag").iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    a, b, c, e = axes.flat
    panel(
        a,
        "A    Regional contrast",
        [
            ("All participants", row(), INK),
            ("ACT first", row(g="ACT_first"), ACT),
            ("ICT first", row(g="ICT_first"), ICT),
            ("Train on ACT", row("ACT"), INK),
            ("Train on ICT", row("ICT"), INK),
        ],
        (-0.1, 0.4),
    )
    panel(
        b,
        "B    Components by task order",
        [
            (k + " / " + label, row(m=m, g=g), color)
            for k, m in [("VS", "VS"), ("AH", "AH"), ("VS minus AH", "D")]
            for label, g, color in [
                ("ACT first", "ACT_first", ACT),
                ("ICT first", "ICT_first", ICT),
            ]
        ],
        (-0.22, 0.4),
    )
    panel(
        c,
        "C    Distance between scans",
        [
            ("Scans 1 + 2", row("12"), ACT),
            ("Scans 2 + 3", row("23"), ACT),
            ("Scans 3 + 4", row("34"), ACT),
            ("Scans 1 + 4", row("14"), ICT),
            ("Adjacent minus far", row("adjacent_minus_far"), INK),
            (
                "Short minus long gap",
                get("main_spacing").query("metric=='short_minus_long'").iloc[0],
                INK,
            ),
        ],
        (-0.37, 0.51),
    )
    panel(
        e,
        "D    Sensitivity to analysis choices",
        [
            ("Original", row(), INK),
            ("Drop first 5", ref("sensitivity_switch", "start_5"), ACT),
            ("Drop first 10", ref("sensitivity_switch", "start_10"), ACT),
            ("Matched later 10", ref("sensitivity_switch", "later_10"), ACT),
            ("No fragile runs", ref("main_support_sensitivity", "intact_support"), INK),
            ("Separate P and U", ref("sensitivity_targets", "net"), ICT),
            ("Also adjust surprise", ref("sensitivity_targets", "strict"), ICT),
        ],
        (-0.09, 0.30),
    )
    for ax in (a, b, c, e):
        ax.set_xlabel("Difference in transfer correlations", color=INK)
    fig.subplots_adjust(
        left=0.166, right=0.978, top=0.832, bottom=0.154, hspace=0.52, wspace=0.57
    )
    fig.text(
        0.035,
        0.94,
        "Task order and the ventral striatum-anterior hippocampus contrast",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.895,
        "19 participants  |  ACT first: 11, ICT first: 8  |  Participant means with 95% t intervals",
        fontsize=11,
        color=INK,
    )
    fig.text(
        0.035,
        0.051,
        "Each region: points-probability (P) minus points-updating (U) transfer. Regional contrast: ventral striatum (VS) minus anterior hippocampus (AH).\nC: shortest versus longest breaks among neighboring scans. D: early-trial deletions affect scans 2-4 only; later control matches retained counts.",
        fontsize=10,
        color=INK,
    )
    fig.savefig(out / "main_context.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
