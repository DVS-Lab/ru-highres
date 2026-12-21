"""Private run-level clock and sample-yield diagnostics."""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def sensitivity(audit, aligned):
    rows = []
    tables = {k: pd.read_csv(aligned / (k + ".tsv"), sep="\t") for k in audit.key}
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        df = audit.copy()
        df["kept"] = [
            ((v.baseline_fraction >= threshold) & (v.post_fraction >= threshold)).sum()
            for v in tables.values()
        ]
        good = df[df.clock_candidate.eq(True) & (df.valid >= 0.5) & (df.kept >= 20)]
        rows.append(
            dict(
                threshold=threshold,
                runs=len(good),
                trials=good.kept.sum(),
                participants=good.person.nunique(),
                both=(good.groupby("person").task.nunique() == 2).sum(),
            )
        )
    return pd.DataFrame(rows)


def plot(aligned, dest):
    audit = pd.read_csv(aligned / "audit.tsv", sep="\t")
    audit = audit[audit.status == "ok"].copy()
    audit["person"] = audit.key.str.split("_").str[0]
    audit["task"] = audit.key.str.split("_").str[1]
    selected = audit[audit.screen.eq(True)]
    if selected.empty:
        raise ValueError("No passing runs")
    traces = [dict(np.load(aligned / (k + "_traces.npz"))) for k in selected.key]
    gaze = pd.read_csv(aligned / "gaze.tsv", sep="\t")
    data = sensitivity(audit, aligned)
    print(data.to_string(index=False))
    teal, orange, ink = "#00736b", "#c75224", "#1b2933"
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.edgecolor": "#bdc9cd",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3))
    fig.subplots_adjust(left=0.065, right=0.974, top=0.68, bottom=0.25, wspace=0.38)
    fig.text(0.04, 0.89, "Can we time-lock the pupil recordings?", fontsize=22, weight="bold")
    fig.text(
        0.04,
        0.81,
        f"{len(audit)} recordings   /   {len(selected)} runs pass the 70% screen   /   "
        f"{selected.person.nunique()} participants   /   {int(selected.usable.sum())} feedback windows",
        fontsize=13,
    )
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#e0e5e7", lw=0.7)
        ax.set_axisbelow(True)
    a, b, c = axes
    for ax, title in zip(
        axes, ["Gaze and chosen deck", "Pupil around feedback", "Coverage tradeoff"], strict=True
    ):
        ax.set_title(title, loc="left", fontsize=14, pad=13, weight="bold")
    for ax in [a, b]:
        ax.axvline(0, color=ink, lw=1, ls=":")
    for pair, color, label in [("matched", teal, "Correct log"), ("swapped", orange, "Other run")]:
        curve = gaze[gaze.pair == pair].groupby("lag").r.apply(lambda x: x.abs().median())
        a.plot(curve.index, curve.values, c=color, lw=2.4, label=label)
    a.set(xlabel="Seconds from button response", ylabel="Median absolute correlation", ylim=(0, 1))
    a.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    times = traces[0]["pupil_lag"]
    low, mid, high = np.nanpercentile([x["pupil"] for x in traces], [25, 50, 75], axis=0)
    b.fill_between(times, low, high, color=teal, alpha=0.13, label="Run IQR")
    b.plot(times, mid, color=teal, lw=2, label="Median")
    b.axhline(0, color=ink, lw=0.7)
    b.set(xlabel="Seconds from feedback", ylabel="Diameter proxy vs. baseline (%)")
    b.legend(frameon=False, fontsize=9, loc="upper left")
    for col, label, color in [("participants", "Any task", teal), ("both", "Both tasks", orange)]:
        c.plot(data.threshold * 100, data[col], color=color, lw=2.4, marker="o", label=label)
    c.axvline(70, color=ink, lw=1, ls=":")
    c.set(
        xlabel="Samples required per window (%)",
        ylabel="Participants",
        ylim=(0, 16),
        xticks=[50, 60, 70, 80, 90],
    )
    c.legend(frameon=False, fontsize=9, loc="upper right")
    fig.text(
        0.04,
        0.08,
        "Exploratory QC   /   Assumed common run start, no hardware trigger. "
        "Left and center summarize screened runs, not independent participants.",
        fontsize=11,
    )
    fig.savefig(dest, dpi=112)
    plt.close(fig)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if args.dest.exists():
        raise FileExistsError(args.dest)
    plot(**vars(args))
