"""Vector manuscript panels from the private paired analyses. No imaging data in Git."""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from archive_bins import programmed
from feedback import check
from manuscript_stats import REGIONS, summarize

INK, MUTED, GRID = "#162D3D", "#476273", "#DDE5E9"
POINT, LETTER, SHIFT, DELTA, GRAY = "#B34814", "#006D91", "#834782", "#006854", "#657581"
TASK = [("Points", POINT, "o"), ("Letters", LETTER, "s")]
TARGETS = [("Predictability", LETTER, "s"), ("Belief shift", SHIFT, "^")]
NAMES = ["Ant. hippocampus", "Post. hippocampus", "Dorsal striatum", "Ventral striatum"]
WIDTH = 7.15


def panel(fig, x, y, label, title):
    fig.text(x, y, label, weight="bold", size=12, va="baseline")
    fig.text(x + 0.036, y, title, weight="bold", size=9, va="baseline")


def canvas(height):
    return plt.figure(figsize=(WIDTH, height), facecolor="white")


def design(qc):
    fig = canvas(4.45)
    panel(fig, 0.008, 0.947, "A", "Counterbalanced scan order")
    for i, first in enumerate(["affective", "informative"]):
        y = 0.853 - i * 0.084
        n = (qc.first_task == first).sum()
        fig.text(0.016, y, f"{TASK[i][0]} first  (n = {n})", va="center")
        for j in range(4):
            name, color, _ = TASK[(j + i) % 2]
            x = 0.243 + 0.191 * j
            fig.add_artist(Rectangle((x, y - 0.033), 0.178, 0.066, fc=color, lw=0))
            fig.text(
                x + 0.089,
                y,
                f"{name}  {j // 2 + 1}",
                ha="center",
                va="center",
                color="white",
                weight="bold",
            )
    panel(fig, 0.008, 0.648, "B", "Outcome frequencies by deck")
    for i, (label, color, _) in enumerate(TASK):
        symbols = ("1234", "DKXZ")[i]
        x = 0.085 + 0.50 * i
        fig.text(x + 0.187, 0.579, label, ha="center", weight="bold", color=color)
        for j, symbol in enumerate(symbols):
            cx = x + 0.094 * j
            fig.text(cx + 0.045, 0.52, symbol, ha="center", weight="bold")
            for k in [1, 2, 3]:
                y = 0.43 - 0.078 * (k - 1)
                p = programmed(k, symbol) * 10 if i else 25
                if j == 0:
                    fig.text(x - 0.013, y + 0.033, f"Deck {k}", va="center", ha="right", size=7.5)
                shade = np.array(matplotlib.colors.to_rgb(color))
                fc = 1 - (1 - shade) * (p / 40) ** 1.6
                fig.add_artist(Rectangle((cx, y), 0.09, 0.071, fc=fc, lw=0))
                fig.text(
                    cx + 0.045,
                    y + 0.035,
                    f"{p}%",
                    color="white" if p >= 40 else INK,
                    ha="center",
                    va="center",
                    size=8,
                    weight="bold",
                )
    panel(fig, 0.008, 0.185, "C", "Trial sequence")
    for x, w, txt, caption in [
        (0.015, 0.219, "Choose a deck", "Up to 2.5 s"),
        (0.249, 0.24, "Delay", "Until 7 to 10 s from onset"),
        (0.504, 0.219, "Point or letter", "1 s"),
        (0.738, 0.24, "Fixation", "6 to 12 s"),
    ]:
        fig.add_artist(Rectangle((x, 0.072), w, 0.063, fc="#E8EFF1", lw=0))
        fig.text(x + w / 2, 0.103, txt, ha="center", va="center", weight="bold", size=8)
        fig.text(x + w / 2, 0.021, caption, ha="center", size=7.3)
    return fig


def scale(ax, limits, ticks, xlabel, labels, reference=0):
    ax.spines[:].set_visible(False)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel, size=7.6, color=MUTED, labelpad=4)
    ax.set_ylim(len(labels) - 0.47, -0.53)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.tick_params(length=0, labelsize=7.4, pad=4)
    ax.tick_params(axis="x", colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.axvline(reference, lw=0.85, color=MUTED, zorder=1)


def dot(ax, y, mean, low, high, color, marker, filled=True):
    check(ax.get_xlim()[0] <= low <= mean <= high <= ax.get_xlim()[1], "Interval would be clipped")
    ax.plot([low, high], [y, y], color=color, lw=1.2, solid_capstyle="round")
    ax.plot(
        mean,
        y,
        marker=marker,
        ms=4.5,
        markeredgewidth=0.75,
        mec=color,
        mfc=color if filled else "white",
        ls="",
        zorder=4,
    )


def legend(fig, x, y, keys):
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            color=color,
            ls="",
            mfc="white" if label.startswith("Imaging subset") else color,
            ms=4.8,
            label=label,
        )
        for label, color, marker in keys
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(x, y),
        ncol=len(handles),
        fontsize=7.5,
        frameon=False,
        handlelength=0.9,
        handletextpad=0.35,
        borderaxespad=0,
        borderpad=0,
        columnspacing=1.15,
    )


def behavior_panels(behavior):
    fig = canvas(4.25)
    n = [behavior[k]["slope"]["affective"]["n"] for k in ("behavior", "imaging")]
    legend(
        fig,
        0.248,
        0.976,
        [(f"Behavioral sample (n = {n[0]})", INK, "o"), (f"Imaging subset (n = {n[1]})", INK, "s")],
    )
    for i, (key, title, xlabel, limits, ticks, labels) in enumerate(
        [
            (
                "identity_gain",
                "Does deck identity predict outcomes?",
                "Forecast gain  (bits per outcome)",
                (-0.05, 0.25),
                [-0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25],
                ["Point task", "Letter task", "Letters minus points"],
            ),
            (
                "slope",
                "Does feedback predict repeating the deck?",
                "Change in repeat probability  (pp per SD)",
                (-32, 22),
                [-30, -20, -10, 0, 10, 20],
                ["Point magnitude", "Letter belief shift", "Letters minus points"],
            ),
        ]
    ):
        y = 0.865 - 0.442 * i
        panel(fig, 0.006, y, ("A", "B")[i], title)
        ax = fig.add_axes([0.252, y - 0.288, 0.5, 0.25])
        scale(ax, limits, ticks, xlabel, labels)
        for j, (name, col) in enumerate(
            [("affective", POINT), ("informative", LETTER), ("letters_minus_points", DELTA)]
        ):
            for cohort, dy, marker in [("behavior", -0.211, "o"), ("imaging", 0.211, "s")]:
                val = behavior[cohort][key][name]
                dot(ax, j + dy, val["mean"], *val["ci"], col, marker, cohort == "behavior")
                digits = 3 if i == 0 else 1
                label = f"{val['mean']:.{digits}f}  [{val['ci'][0]:.{digits}f}, {val['ci'][1]:.{digits}f}]"
                ax.text(
                    1.035,
                    j + dy,
                    label.replace("-", "\N{MINUS SIGN}"),
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=7.2,
                    color=col,
                )
        fig.text(0.769, y, "Mean  [95% CI]", weight="bold", size=7.5)
    return fig


def row(data, family, model, metric, region, sample="available", direction="both"):
    hit = data[
        (data.family == family)
        & (data.model == model)
        & (data.metric == metric)
        & (data.roi == region)
        & (data["sample"] == sample)
        & (data.direction == direction)
    ]
    check(len(hit) == 1, "Nonunique panel estimate")
    return hit.iloc[0]


def forest(fig, table, i, title, family, series, limits, ticks, xlabel, reference=0):
    left = (0, 0.504)[i % 2]
    top = (0.954, 0.447)[i // 2]
    panel(fig, left + 0.004, top, "ABCD"[i], title)
    legend(fig, left + 0.009, top - 0.026, [item[2] for item in series])
    ax = fig.add_axes([left + 0.193, top - 0.353, 0.285, 0.26])
    labels = []
    for name, region in zip(NAMES, REGIONS, strict=True):
        counts = {row(table, family, m, k, region).n for m, k, _ in series}
        check(len(counts) == 1, "Different cohorts in one panel")
        labels.append(f"{name}  ({counts.pop()})")
    scale(ax, limits, ticks, xlabel, labels, reference)
    for j, region in enumerate(REGIONS):
        for h, (model, key, (_, color, marker)) in enumerate(series):
            v = row(table, family, model, key, region)
            dot(
                ax,
                j + (h - (len(series) - 1) / 2) * (0.26 if len(series) == 3 else 0.35),
                v["mean"],
                v.low,
                v.high,
                color,
                marker,
            )


def separation(table):
    fig = canvas(5.08)
    forest(
        fig,
        table,
        0,
        "Archived fixed-effects maps",
        "archive",
        [
            ("level2", "within_act", TASK[0]),
            ("level2", "within_ict", TASK[1]),
            ("level2", "across", ("Across tasks", GRAY, "^")),
        ],
        (-0.075, 0.41),
        [0, 0.1, 0.2, 0.3, 0.4],
        "Mean pattern similarity  (r)",
    )
    forest(
        fig,
        table,
        1,
        "Same archived first-level maps",
        "archive",
        [
            ("pooled", "difference", ("Pooled", GRAY, "o")),
            ("separate", "difference", ("Separate runs", DELTA, "D")),
        ],
        (-0.085, 0.085),
        [-0.08, -0.04, 0, 0.04, 0.08],
        "Points minus letters  (difference in r)",
    )
    forest(
        fig,
        table,
        2,
        "Revised: independent runs",
        "separation",
        [("programmed", "affective", TASK[0]), ("programmed", "informative", TASK[1])],
        (-0.045, 0.045),
        [-0.04, -0.02, 0, 0.02, 0.04],
        "Within minus across tasks  (difference in r)",
    )
    forest(
        fig,
        table,
        3,
        "Revised: letter definitions",
        "separation",
        [
            ("programmed", "difference", ("Programmed", DELTA, "D")),
            ("count_rank", "difference", ("Count rank", GRAY, "o")),
        ],
        (-0.05, 0.05),
        [-0.04, -0.02, 0, 0.02, 0.04],
        "Points minus letters  (difference in r)",
    )
    return fig


def magnitude(table):
    fig = canvas(5.08)
    for i, (model, title) in enumerate(
        [("archive", "Archived magnitude RSA"), ("programmed", "Revised magnitude RSA")]
    ):
        forest(
            fig,
            table,
            i,
            title,
            "magnitude",
            [(model, "affective", TASK[0]), (model, "informative", TASK[1])],
            (-0.72, 0.72),
            [-0.6, -0.3, 0, 0.3, 0.6],
            "Level vs. cross-run similarity  (r)",
        )
    forest(
        fig,
        table,
        2,
        "Cross-task decoding",
        "r",
        [("standard", "programmed", TARGETS[0]), ("standard", "shift_pp", TARGETS[1])],
        (-0.11, 0.11),
        [-0.10, -0.05, 0, 0.05, 0.10],
        "Held-out partial correlation  (r)",
    )
    forest(
        fig,
        table,
        3,
        "Paired decoding contrast",
        "r",
        [("standard", "difference", ("Predictability minus belief shift", DELTA, "D"))],
        (-0.17, 0.17),
        [-0.15, -0.075, 0, 0.075, 0.15],
        "Difference in held-out r",
    )
    return fig


def supplement(table, v, diagnostics, qc):
    fig = canvas(5.08)
    panel(fig, 0.007, 0.95, "A", "Ventral striatum: individual transfer")
    ax = fig.add_axes([0.093, 0.584, 0.31, 0.308])
    ax.spines[:].set_visible(False)
    ax.set_xticks([0, 1], ["Predictability", "Belief shift"], fontsize=7.7)
    ax.set_ylabel("Held-out partial r", fontsize=8)
    ax.tick_params(length=0, pad=4, labelsize=7.6)
    ax.axhline(0, lw=0.8, color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_xlim(-0.25, 1.25)
    for sub, person in v.iterrows():
        keep = qc.loc[sub, "lower_motion"]
        ax.plot(
            [0, 1],
            [person.programmed, person.shift_pp],
            lw=0.75,
            color="#AEBCC2" if keep else POINT,
            ls="-" if keep else "--",
            alpha=0.88,
        )
    for i, col in enumerate(["programmed", "shift_pp"]):
        ax.scatter(
            np.repeat(i, len(v)),
            v[col],
            s=11,
            c=TARGETS[i][1],
            edgecolors="white",
            linewidths=0.35,
            zorder=4,
        )
    panel(fig, 0.48, 0.95, "B", "Ventral striatum: sensitivity")
    ns = qc.lower_motion.sum()
    entries = [
        ("All participants", "both", "available"),
        (f"Lower motion (n = {ns})", "both", "lower_motion"),
        ("Train on points", "affective", "available"),
        ("Train on letters", "informative", "available"),
    ]
    controls = [("Mutual adjustment", "conditional"), ("No time or exposure", "no_time_exposure")]
    ax = fig.add_axes([0.69, 0.59, 0.28, 0.315])
    scale(
        ax,
        (-0.04, 0.185),
        [0, 0.05, 0.1, 0.15],
        "Predictability minus shift  (difference in r)",
        [name for name, *_ in entries + controls],
    )
    for j, (_, direction, sample) in enumerate(entries):
        d = row(table, "r", "standard", "difference", "ventral", sample, direction)
        dot(ax, j, d["mean"], d.low, d.high, DELTA if j == 0 else GRAY, "D" if j == 0 else "o")
    for j, (_, key) in enumerate(controls, start=len(entries)):
        d = diagnostics.query("model==@key & metric=='transfer_r'").iloc[0]
        dot(ax, j, d.difference, d.low, d.high, GRAY, "o")
    forest(
        fig,
        table,
        2,
        "High vs. low decoding",
        "auc",
        [("standard", "programmed", TARGETS[0]), ("standard", "shift_pp", TARGETS[1])],
        (0.435, 0.565),
        [0.45, 0.50, 0.55],
        "Held-out ROC AUC",
        reference=0.5,
    )
    forest(
        fig,
        table,
        3,
        "Paired binary contrast",
        "auc",
        [("standard", "difference", ("Predictability minus belief shift", DELTA, "D"))],
        (-0.085, 0.085),
        [-0.08, -0.04, 0, 0.04, 0.08],
        "Difference in ROC AUC",
    )
    return fig


def render(inputs, archive, diagnostics, out):
    table, v, diag, qc, behavior = summarize(inputs, archive, diagnostics)
    out.mkdir(parents=True, mode=0o700, exist_ok=True)
    table.to_csv(out / "estimates.tsv", index=False, sep="\t", na_rep="n/a")
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": "reward",
        }
    )
    for name, fig in [
        ("Figure-1", design(qc)),
        ("Figure-2", behavior_panels(behavior)),
        ("Figure-3", separation(table)),
        ("Figure-4", magnitude(table)),
        ("Figure-S1", supplement(table, v, diag, qc)),
    ]:
        fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None})
        fig.savefig(out / (name + ".png"), dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["inputs", "archive", "diagnostics", "out"]:
        parser.add_argument(arg, type=Path)
    render(**vars(parser.parse_args()))
