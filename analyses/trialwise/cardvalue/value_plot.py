"""Private diagnostic plots; do not export individual data or images from the analysis host."""

from pathlib import Path
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(os.environ["O"])


def data(label):
    return pd.read_csv(OUT / "export" / (label + ".tsv"), sep="\t")


def finish(fig, name, private=False):
    fig.tight_layout(pad=1.8)
    folder = OUT if private else OUT / "export"
    fig.savefig(folder / (name + ".png"), dpi=150)
    plt.close(fig)


def main():
    plt.rcParams.update(
        {"axes.spines.right": False, "axes.spines.top": False, "font.size": 10}
    )
    profile = (
        data("regional_profile")
        .query("roi=='ventral' and spec=='adjusted' and run==0")
        .set_index("term")
    )
    for private in (True, False):
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.3))
        if private:
            people = pd.read_csv(OUT / "profile_people.tsv", sep="\t").query(
                "roi=='ventral' and spec=='adjusted'"
            )
        for a, names, labels in [
            (ax[0], ["loss", "neutral", "gain"], ["Loss", "Five", "Gain"]),
            (ax[1], ["A", "B", "H"], ["Gain - five", "Five - loss", "Nonzero - five"]),
        ]:
            z = profile.loc[names]
            if private:
                a.plot(
                    people.groupby("subject")[names].mean().T.values,
                    color="#b2c4c4",
                    lw=0.85,
                )
            a.axhline(0, ls=":", color="#485868")
            a.errorbar(
                np.arange(3),
                z["mean"],
                yerr=z["high"] - z["mean"],
                color="#007c74",
                capsize=5,
                marker="o",
                lw=2,
                ls="-" if a == ax[0] else "none",
            )
            a.set_xticks(range(3), labels)
            a.set_ylabel("Signal percentage points")
            a.margins(x=0.20)
        fig.suptitle(
            "Monetary feedback in ventral striatum   |   17 participants, 95% intervals"
        )
        finish(fig, "participant_steps" if private else "monetary", private)
    f = data("transfer_matrix").query(
        "roi=='ventral' and kind=='pattern' and source=='both' and method=='adjusted' and run==0"
    )
    v = f.pivot(index="model", columns="target", values="mean").loc[
        ["GN", "NL", "GL", "salience"], ["points", "U", "S", "P", "Q"]
    ]
    q = (
        data("primary")
        .set_index("contrast")
        .loc[
            [
                "lead",
                "GN_D",
                "D_GN-NL",
                "points_GN-GL",
                "points_GN-NL",
                "salience_S",
                "salience_U",
            ]
        ]
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    m = max(abs(v.values).max(), 0.1)
    a.imshow(v, cmap="PuOr_r", vmin=-m, vmax=m, aspect="auto")
    for (i, j), x in np.ndenumerate(v):
        a.text(
            j,
            i,
            f"{x:+.3f}",
            ha="center",
            va="center",
            color="white" if abs(x) > 0.68 * m else "black",
        )
    a.set_xticks(range(5), ["Points", "Revision", "Surprise", "Schedule", "Forecast"])
    a.set_yticks(
        range(4), ["Gain - five", "Five - loss", "Gain - loss", "Nonzero - five"]
    )
    a.set_title("Signed partial correlations")
    b.axvline(0, color="#566878", ls=":")
    b.errorbar(
        q["mean"],
        np.arange(7),
        xerr=q["high"] - q["mean"],
        fmt="o",
        capsize=3,
        color="#007c74",
    )
    b.set_yticks(
        np.arange(7),
        [
            "GN points",
            "GN points - revision",
            "Task gap: GN - NL",
            "Points: GN - GL",
            "Points: GN - NL",
            "Nonzero: surprise",
            "Nonzero: revision",
        ],
    )
    b.invert_yaxis()
    b.set_title("Within-person estimates and 95% intervals")
    fig.suptitle(
        "Observed transfer from independent monetary runs   |   Spatially centered VS"
    )
    finish(fig, "transfer")
    s = (
        data("support")
        .query("sample=='paired' and mode=='adjusted' and metric=='retained'")
        .set_index("term")
        .loc[["points", "P", "Q", "S", "U", "U_unique"]]
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.4))
    a = axes[0]
    a.barh(range(6), np.ones(6), color="#e1e8e9")
    a.barh(range(6), s["median"], color="#01796f")
    a.set_yticks(
        range(6),
        ["Points", "Schedule", "Forecast", "Surprise", "Revision", "Unique revision"],
    )
    a.set_xlabel("Median fraction of raw variance")
    a.set_title("Observed schedules")
    a.invert_yaxis()
    rec = data("simulated_recovery")
    for a, k in zip(axes[1:], ["U", "S"]):
        z = rec[(rec.scenario == "equal") & (rec.target == k)].sort_values(
            ["scale", "effect"]
        )
        for j, (col, label) in enumerate(
            [("ACT", "Points"), ("ICT", "Revision" if k == "U" else "Surprise")]
        ):
            a.bar(
                np.arange(4) + 0.34 * (j - 0.5),
                z[col + "_detect"],
                width=0.33,
                color=("#007c74", "#a24926")[j],
                label=label,
            )
        a.set_xticks(
            range(4), ["Raw\n.10", "Raw\n.25", "Residual\n.10", "Residual\n.25"]
        )
        a.set_ylim(0, 1.04)
        a.set_ylabel("Positive detection rate")
        a.set_title("Simulated equal signals")
        a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    fig.suptitle(
        "Usable variation and conditional recovery   |   17-person designs, 1,000 groups per scenario"
    )
    finish(fig, "sensitivity")


if __name__ == "__main__":
    main()
