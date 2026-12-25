"""Aggregate-only run diagnostic. All intervals are participant-level."""

import matplotlib.pyplot as plt
from manuscript_stats import tsv
from source_order import setup

TEAL = "#086963"
RUST = "#ac451d"
INK = "#202f42"


def forest(ax, title, rows, xlabel):
    ax.set_title(title, loc="left", weight="bold", color=INK, pad=13)
    ax.axvline(0, color="#909aa2", ls="--", lw=1)
    for i, (_, r, c) in enumerate(rows):
        v = r["mean"]
        ax.errorbar(
            v,
            i,
            xerr=[[v - r.low], [r.high - v]],
            color=c,
            capsize=3,
            ms=6,
            lw=1.7,
            fmt="o",
        )
    ax.set_yticks(range(len(rows)), [name for name, r, c in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.set_xlabel(xlabel, color=INK)
    ax.grid(axis="x", alpha=0.13)


def main():
    o, _, gap, *_ = setup()
    dest = o / "export"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    a, b, c, d = axes.flat
    x = (
        tsv(gap / "export/order.tsv")
        .query("estimator=='film' and roi=='ventral'")
        .set_index(["metric", "source"])
    )
    forest(
        a,
        "A    Ventral striatum transfer",
        [
            (k + " / " + label, x.loc[t, source], color)
            for t, k in [
                ("act", "ACT points"),
                ("ict", "ICT updating"),
                ("transfer", "ACT minus ICT"),
            ]
            for source, label, color in [
                ("first", "run 1", RUST),
                ("second", "run 2", TEAL),
            ]
        ],
        "Transfer r by CardGame training run",
    )
    x = (
        tsv(dest / "order_strata.tsv")
        .query("target_runs=='both'")
        .set_index(["metric", "group"])
    )
    forest(
        b,
        "B    Does main-task order matter?",
        [
            (k + " / " + label, x.loc[t, group], color)
            for t, k in [("act", "ACT"), ("ict", "ICT"), ("contrast", "ACT minus ICT")]
            for group, label, color in [
                ("ACT_first", "ACT first", RUST),
                ("ICT_first", "ICT first", TEAL),
            ]
        ],
        "Change in transfer r (run 2 minus run 1)",
    )
    x = (
        tsv(dest / "motion.tsv")
        .query("metric=='contrast' and group=='all'")
        .set_index("method")
    )
    u = (
        tsv(dest / "time.tsv")
        .query("metric=='contrast' and group=='all'")
        .set_index("method")
    )
    forest(
        c,
        "C    Is the shift sensitive to motion?",
        [
            ("Original", x.loc["base"], INK),
            ("Censor both tasks", x.loc["clean_both"], TEAL),
            ("Same low-motion slots", x.loc["matched_clean"], TEAL),
            ("Partial out motion", x.loc["partial"], TEAL),
            ("Early trials only", u.loc["early"], RUST),
            ("Late trials only", u.loc["late"], RUST),
        ],
        "Run 2 minus run 1 in ACT minus ICT",
    )
    x = tsv(dest / "expression.tsv").query("metric=='score_r'").set_index("task")
    q = tsv(dest / "stability.tsv").set_index(["measure", "metric"])
    forest(
        d,
        "D    Do the decoders agree?",
        [
            ("ACT / full runs", x.loc["affective"], INK),
            ("ICT / full runs", x.loc["informative"], INK),
            ("ACT / within", q.loc["act", "within"], RUST),
            ("ACT / across", q.loc["act", "across"], TEAL),
            ("ICT / within", q.loc["ict", "within"], RUST),
            ("ICT / across", q.loc["ict", "across"], TEAL),
        ],
        "Correlation of scores on the same target trials",
    )
    fig.subplots_adjust(
        left=0.16, right=0.975, bottom=0.15, top=0.86, wspace=0.54, hspace=0.53
    )
    fig.text(
        0.028,
        0.945,
        "CardGame: a run-dependent contrast, not a stable decoder",
        size=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.028,
        0.9,
        "17 participants with two intact runs   /   ACT first: 10   /   ICT first: 7   /   Means and 95% participant t intervals",
        color=INK,
        size=11,
    )
    fig.text(
        0.028,
        0.043,
        "Training run refers to CardGame, always acquired after both main tasks. Motion checks use the original voxel masks.\nWithin and across in D compare disjoint trial halves with matched positions across source runs. All comparisons are exploratory.",
        color=INK,
        size=10,
    )
    fig.savefig(dest / "source.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
