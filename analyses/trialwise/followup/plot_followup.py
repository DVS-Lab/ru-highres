"""Plot aggregate follow-up results, never individual scores."""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

COLORS = ["#087768", "#b04b23", "#38589c", "#854875"]
ROIS = dict(ventral="VS", dorsal="DS", anterior="AH", posterior="PH")


def points(ax, d, y, color, label, scale=1, marker="o"):
    values = d["mean"].to_numpy()
    errors = np.stack([values - d.low, d.high - values])
    ax.errorbar(
        values * scale,
        y,
        xerr=errors * scale,
        fmt=marker,
        color=color,
        label=label,
        ms=6,
        lw=1.8,
        capsize=2,
    )


def setup(ax, labels, ref, title, xlabel):
    ax.set(
        yticks=np.arange(len(labels)),
        yticklabels=labels,
        ylim=(len(labels) - 0.5, -0.5),
        xlabel=xlabel,
    )
    ax.axvline(ref, ls="--", color="#69767e", lw=1)
    ax.set_title(title, loc="left", fontsize=12, pad=12, weight="bold")
    ax.grid(axis="x", color="#e6e9ec")
    ax.set_axisbelow(True)


def main(root):
    def table(k):
        return pd.read_csv(root / (k + ".tsv"), sep="\t")

    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": "#142533",
            "axes.labelcolor": "#243644",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "ytick.major.size": 0,
            "xtick.major.size": 0,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 11.5))
    fig.subplots_adjust(
        left=0.135, right=0.97, top=0.89, bottom=0.11, wspace=0.45, hspace=0.72
    )
    fig.text(
        0.03,
        0.963,
        "Reward and information  /  Regional response and pattern checks",
        weight="bold",
        size=17,
    )
    fig.text(
        0.03,
        0.93,
        "19 participants   |   Point estimates and 95% intervals   |   Dashed lines mark zero, uniform choice or chance",
        size=11,
    )
    a, b, c, d, e, f = axes.ravel()
    v = table("regional").query("sample=='main' and spec=='adjusted' and method=='ar'")
    for j, (name, label) in enumerate(
        [("points", "Points"), ("expectedness", "Expectedness")]
    ):
        q = v[v.target == name].set_index("roi").loc[[*ROIS, "V1V2"]]
        points(
            a,
            q,
            np.arange(len(q)) + (j - 0.5) * 0.32,
            COLORS[j],
            label,
            marker=["o", "s"][j],
        )
    setup(
        a,
        [*ROIS.values(), "V1/V2"],
        0,
        "A   Adjusted feedback slopes",
        "Signal percentage points per SD",
    )
    a.set_xlim(-0.29, 0.51)
    q = table("repeat").query("sample=='main'")
    for j, (task, label) in enumerate(
        [("affective", "Points"), ("informative", "Letter probability")]
    ):
        points(
            b,
            q[q.task == task].set_index("spec").loc[["low", "high"]],
            np.arange(2) + (j - 0.5) * 0.33,
            COLORS[j],
            label,
            marker=["o", "s"][j],
        )
    setup(b, ["Low", "High"], 1 / 3, "B   Next choice repeats the deck", "Repeat rate")
    b.xaxis.set_major_formatter(PercentFormatter(1, 0))
    b.set_xlim(0, 0.64)
    cdata = table("h4").query("sample=='main' and period=='change'")
    for j, spec in enumerate(["full", "matched"]):
        points(
            c,
            cdata[cdata.spec == spec].set_index("roi").loc[list(ROIS)],
            np.arange(4) + (j - 0.5) * 0.32,
            COLORS[j + 2],
            ["All trials", "Matched"][j],
            marker=["o", "s"][j],
        )
    setup(
        c,
        list(ROIS.values()),
        0,
        "C   H4: change in ordered match",
        "Second minus first half (correlation units)",
    )
    c.legend(frameon=False, fontsize=9, loc="upper right")
    z = table("identity").query("sample=='main'").set_index("task")
    points(d, z.loc[["affective", "informative"]], [0, 1], COLORS[2], "Identity")
    setup(
        d,
        ["Digits", "Letters"],
        0.25,
        "D   Visual identity across runs",
        "V1/V2 balanced accuracy",
    )
    d.set_xlim(0.18, 0.32)
    d.xaxis.set_major_formatter(PercentFormatter(1, 0))
    q = table("injection").query("kind=='game'")
    for j, (r, label) in enumerate(ROIS.items()):
        t = q[q.roi == r]
        e.plot(t["mean"], t.positive, label=label, color=COLORS[j], lw=2)
        e.fill_between(t["mean"], t.low, t.high, color=COLORS[j], alpha=0.10)
    e.axhline(0.8, color="#69767e", ls="--")
    e.set(
        xlim=(0, 0.035),
        ylim=(0, 1.03),
        xlabel="Mean simulated within-minus-between correlation",
    )
    e.yaxis.set_major_formatter(PercentFormatter(1, 0))
    e.set_title(
        "E   Detecting injected game patterns", loc="left", pad=12, weight="bold"
    )
    e.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")
    for j, (method, label) in enumerate(
        [("ar", "ROI time series"), ("film", "FILM trial maps")]
    ):
        v = table("regional").query(
            "sample=='main' and spec=='adjusted' and roi=='ventral' and method==@method"
        )
        points(
            f,
            v.set_index("target").loc[
                ["expectedness_run1", "expectedness_run2", "expectedness"]
            ],
            np.arange(3) + (j - 0.5) * 0.32,
            COLORS[j + 2],
            label,
            marker=["o", "s"][j],
        )
    setup(
        f,
        ["Run 1", "Run 2", "Both"],
        0,
        "F   VS expectedness by run",
        "Signal percentage points per SD",
    )
    f.legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(
        0.03,
        0.05,
        "A-B: teal = points, orange = letters.  C: positive change favors higher points with rarer letters.  E: 2,000 residual replays per amplitude.",
        size=10,
    )
    fig.text(
        0.03,
        0.028,
        "VS / DS: ventral / dorsal striatum.  AH / PH: anterior / posterior hippocampus.  Expectedness is modeled log probability, not a rating.",
        size=10,
    )
    for ext in ("pdf", "png"):
        fig.savefig(root / ("followup." + ext), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
