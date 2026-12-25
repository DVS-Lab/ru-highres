"""Aggregate diagnostics plus a separate host-only participant panel."""

import numpy as np
import matplotlib.pyplot as plt
from manuscript_stats import tsv
from study import roots, ICT


def draw(ax, z, labels, ref=0):
    a = z["mean"].values
    ax.axhline(ref, color="0.65", ls=":", lw=1.2)
    ax.errorbar(
        range(len(a)),
        a,
        [a - z.low, z.high - a],
        fmt="o",
        color="#135c65",
        capsize=4,
        lw=1.7,
    )
    ax.set_xticks(range(len(a)), labels)
    ax.margins(x=0.13)


def main():
    o, *_ = roots()

    def read(n):
        return tsv(o / "export" / (n + ".tsv"))

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    axes = axes.ravel()
    sup = (
        read("support")
        .query("level_1=='fraction'")
        .set_index("roi")
        .loc[["ventral", "dorsal", "anterior", "posterior", "V1V2"]]
    )
    draw(
        axes[0],
        sup.rename(columns={"min": "low", "max": "high"}),
        ["VS", "DS", "AH", "PH", "V1/2"],
        0.5,
    )
    axes[0].set(
        title="A   Common ROI support",
        ylabel="Fraction (mean and range)",
        ylim=(0.45, 1.06),
    )
    v = (
        read("validation")
        .query("source==0 and metric=='auc' and roi=='ventral'")
        .set_index("model")
        .loc[["pattern", "mean", "blocks", "nuisance"]]
    )
    draw(axes[1], v, ["Pattern", "Mean", "Blocks", "Nuisance"], 0.5)
    axes[1].set(title="B   CardGame validation", ylabel="VS held-run AUC")
    d = (
        read("transfer")
        .query(
            "source=='pooled' and model=='pattern' and run==0 and score=='adjusted' and roi=='ventral'"
        )
        .set_index("target")
    )
    draw(
        axes[2],
        d.loc[["points", "shift_pp", "points-shift_pp"]],
        ["ACT points", "ICT revision", "Difference"],
    )
    axes[2].set(title="C   CardGame transfer", ylabel="VS partial correlation")
    g = read("glm").query("roi=='ventral'")
    draw(
        axes[3],
        g.query("task=='card' and term.str.startswith('level')").sort_values("term"),
        ["Loss", "Neutral", "Gain"],
    )
    axes[3].set(title="D   CardGame feedback", ylabel="VS coefficient (% signal)")
    draw(
        axes[4],
        g.query("cohort=='main' and term.str.endswith('_sd')")
        .set_index("term")
        .loc[["points_sd", "P_sd", "S_sd", "U_sd"]],
        ["Points", "P", "Surprise", "Revision"],
    )
    axes[4].set(title="E   Main tasks", ylabel="VS % signal per SD")
    b = (
        read("mixed")
        .query("model=='primary'")
        .set_index("term")
        .loc[["patternA", "patternI", "interaction"]]
    )
    draw(axes[5], b.rename(columns={"odds": "mean"}), ["ACT", "ICT", "ACT vs ICT"], 1)
    axes[5].set(title="F   Repeat the deck", ylabel="Odds ratio per SD of VS score")
    fig.suptitle(
        "Main tasks: 19   |   Paired CardGame: 17   |   B-F: 95% intervals, unadjusted",
        fontsize=14,
    )
    fig.savefig(o / "export" / "diagnostics.png", dpi=165)
    plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    u = (
        tsv(o / "folds.tsv")
        .query("model=='pattern' and roi=='ventral'")
        .pivot(index="subject", columns="source", values="auc")
    )
    r = (
        tsv(o / "scores.tsv")
        .query("roi=='ventral' and model=='pattern' and source=='pooled'")
        .pivot_table(index="subject", columns="target", values="adjusted")
    )
    for a, q, labels, y, ref in [
        (ax[0, 0], u, ["Train 1", "Train 2"], "VS AUC", 0.5),
        (
            ax[0, 1],
            r[["points", "shift_pp"]],
            ["Points", "Revision"],
            "VS partial r",
            0,
        ),
    ]:
        a.plot(q.values.T, color="#156367", marker=".", alpha=0.6)
        a.set_xticks([0, 1], labels)
        a.axhline(ref, color="gray", ls=":")
        a.set_ylabel(y)
    z = tsv(o / "trials.tsv")
    q = z[(z.subject == u.index[0]) & (z.task == ICT)]
    for k, c in [("surprise_bits", "#155b5d"), ("shift_pp", "#aa3b26")]:
        a = ax[1, 0]
        a.plot(
            q.trial + (q.run - 1) * 40,
            (q[k] - q[k].mean()) / q[k].std(),
            label=k,
            color=c,
        )
        a.axvline(40.5, color="0.7", ls=":")
        a.set(xlabel="Scheduled ICT trial", ylabel="Within-person SD")
    a.legend()
    vals = (
        tsv(o / "individual_loss.tsv")
        .query("model=='pattern' and term=='shift_pp' and task=='both'")
        .gain
    )
    ax[1, 1].plot(np.sort(vals), np.arange(len(vals)), "o", color="#155b5d")
    ax[1, 1].axvline(0, color="gray", ls=":")
    ax[1, 1].set(xlabel="Log loss saved per trial", ylabel="Held-out person (rank)")
    fig.savefig(o / "individual.png", dpi=145)


if __name__ == "__main__":
    main()
