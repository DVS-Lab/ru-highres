"""Generate a private aggregate diagnostic figure (not a manuscript figure)."""

import numpy as np
import matplotlib.pyplot as plt
from gap_stage import paths
from manuscript_stats import tsv


def intervals(ax, rows, names, title, xlabel):
    ax.axvline(0, color="#929ba2", lw=1, ls="--")
    for i, row in enumerate(rows):
        c = "#116769" if i % 2 == 0 else "#98421c"
        m = row["mean"]
        ax.errorbar(
            m,
            i,
            xerr=[[m - row.low], [row.high - m]],
            fmt="o",
            color=c,
            capsize=4,
            ms=6,
            lw=2,
        )
    ax.set_yticks(np.arange(len(names)), names)
    ax.set_ylim(len(names) - 0.55, -0.45)
    ax.set_title(title, loc="left", weight="bold", pad=14)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", alpha=0.15)


def main():
    o, *_ = paths()
    dest = o / "export"

    def read(k):
        return tsv(dest / (k + ".tsv"))

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8))
    a, b, c, d = axes.flat
    clock = read("clock_check").query("metric=='dr'").set_index("task")
    intervals(
        a,
        [clock.loc[i] for i in ["all", "affective", "informative", "card"]],
        ["All tasks", "ACT", "ICT", "CardGame"],
        "A   Held-out visual timing check",
        "Timestamp minus nominal clock (r)",
    )
    main = (
        read("main_clock").query("target=='diff' and roi=='VS-AH'").set_index("clock")
    )
    intervals(
        b,
        [main.loc[i] for i in ["film", "nominal", "stamp", "change"]],
        ["FILM", "GLS, 2 s", "GLS, timestamp", "Paired change"],
        "B   Main task contrast, N = 19",
        "VS minus AH: probability minus updating (r)",
    )
    z = (
        read("deletion")
        .query("metric=='pattern_r' and method=='matched_nominal'")
        .set_index("roi")
    )
    q = (
        read("replay")
        .query("metric=='pattern_r' and method=='replay_nominal'")
        .set_index("roi")
    )
    for j, row in enumerate([z, q]):
        for i, k in enumerate(["ventral", "dorsal", "anterior", "posterior", "V1V2"]):
            v = row.loc[k]
            c.plot(
                [v.minimum, v.maximum],
                [i + 0.24 * j] * 2,
                lw=2,
                color=["#116769", "#98421c"][j],
            )
            c.scatter(
                v["median"],
                i + 0.24 * j,
                color=["#116769", "#98421c"][j],
                s=32,
                label=["Post, 18", "Raw, 2"][j] if not i else None,
            )
    c.legend(loc="lower left", frameon=False, fontsize=9)
    c.set_yticks(np.arange(5) + 0.12, ["VS", "DS", "AH", "PH", "V1/V2"])
    c.set_ylim(4.8, -0.6)
    c.set_xlim(0, 1)
    c.set_title("C   Trial maps vs intact runs", loc="left", weight="bold", pad=14)
    c.set_xlabel("Spatial r (median and participant range)")
    c.spines[["top", "right", "left"]].set_visible(False)
    c.grid(axis="x", alpha=0.15)
    f = read("cohorts").query(
        "roi=='ventral' and metric=='transfer' and clock!='stamp'"
    )
    spec = [
        ("film", "paired", "available"),
        ("film", "complete", "available"),
        ("adjacent", "complete", "available"),
        ("adjacent", "sensitivity", "available"),
        ("reml", "sensitivity", "available"),
    ]
    order = (
        read("order")
        .query("roi=='ventral' and metric=='transfer' and estimator=='film'")
        .set_index("source")
    )
    intervals(
        d,
        [f.set_index(["estimator", "group", "source"]).loc[k] for k in spec]
        + [order.loc[k] for k in ("first", "second")],
        [
            "FILM, 17",
            "FILM, 18",
            "GLS, 18",
            "GLS, 19",
            "REML, 19",
            "FILM run 1, 17",
            "FILM run 2, 17",
        ],
        "D   CardGame transfer in VS",
        "Points minus updating (r)",
    )
    fig.subplots_adjust(
        left=0.11, right=0.97, bottom=0.14, top=0.86, hspace=0.54, wspace=0.49
    )
    fig.text(
        0.035,
        0.945,
        "Timing and missing-frame checks",
        fontsize=18,
        weight="bold",
        color="#183644",
    )
    fig.text(
        0.035,
        0.045,
        "Means and 95% participant t intervals except C. Post: frames removed after preprocessing. Raw: removed before preprocessing.\nGLS in D uses adjacent residuals; REML fits the residual covariance. N = 19 includes incomplete source scans and is exploratory.",
        fontsize=10,
        color="#485661",
    )
    fig.savefig(dest / "validation.png", dpi=160)


if __name__ == "__main__":
    main()
