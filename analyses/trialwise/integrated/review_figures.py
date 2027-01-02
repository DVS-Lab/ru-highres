"""Generate review figures exclusively from previously reviewed aggregate tables."""

import os
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t

ACT, ICT, REF, ALT, INK = "#b94909", "#006b80", "#625e70", "#9764a3", "#1e2835"
METHODS = ["ar", "film"]
ROI = ["ventral", "dorsal", "anterior", "posterior"]
SHORT = ["VS", "DS", "AH", "PH"]
ROOT = Path(os.environ["REVIEW"])


def data(key):
    return pd.read_csv(ROOT / "tables" / (key + ".tsv"), sep="\t")


def start(title, subtitle):
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 5.36))
    fig.subplots_adjust(
        left=0.107, right=0.969, top=0.786, bottom=0.135, hspace=0.77, wspace=0.43
    )
    fig.text(0.045, 0.923, title, fontsize=14, weight="bold")
    fig.text(0.045, 0.873, subtitle, fontsize=8.7, color=REF)
    for a in ax.flat:
        a.grid(axis="y", lw=0.5, color="#dbe1e4")
        a.set_axisbelow(True)
        a.tick_params(length=2.5, pad=3)
        a.margins(x=0.13, y=0.16)
    return fig, ax.ravel()


def label(ax, title, units="", zero=True):
    ax.set_title(title, loc="left", weight="bold", pad=8, fontsize=9.5)
    ax.set_ylabel(units, labelpad=3)
    if zero:
        ax.axhline(0, lw=0.75, color="#8995a1", zorder=0)


def finish(fig, title, note):
    fig.text(0.045, 0.027, note, fontsize=7.4, color=REF)
    dest = ROOT / "figures"
    dest.mkdir(exist_ok=True)
    for ext, dpi in (("svg", 350), ("png", 185), ("tif", 600)):
        args = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}
        fig.savefig(dest / f"{title}.{ext}", dpi=dpi, **args)
    plt.close(fig)


def points(ax, rows, labels, color=INK, shift=0, marker="o", scale=1):
    x = np.arange(len(rows))
    for i, (_, r) in enumerate(rows.iterrows()):
        se = (
            r["sem"] if "sem" in r else (r.high - r.low) / (2 * t.ppf(0.975, 17.999999))
        )
        ax.errorbar(
            i + shift,
            r["mean"] * scale,
            yerr=se * scale,
            fmt=marker,
            ms=5.4,
            capsize=2.7,
            elinewidth=1.15,
            color=color[i] if isinstance(color, list) else color,
        )
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.48, len(rows) - 0.52)


def legend(ax, names, colors, **kwargs):
    handles = [
        Line2D([0], [0], ls="", marker=s, color=c, label=k, ms=5)
        for k, c, s in zip(names, colors, "osD^")
    ]
    ax.legend(
        handles=handles,
        ncol=len(handles),
        frameon=False,
        handlelength=0.75,
        columnspacing=0.9,
        handletextpad=0.35,
        fontsize=7,
        **kwargs,
    )


def exploration():
    fig, (a, b, c, d) = start(
        "A    Sampling less-observed decks",
        "Fitted choice probabilities across matched deficits  /  19 participants, two runs per game",
    )
    for name, color in zip(["ACT", "ICT"], [ACT, ICT]):
        g = data("curves").query("task==@name and abs(step)<=6")
        a.plot(g.step, g.predicted, color=color, lw=1.8, label=name)
        a.fill_between(
            g.step,
            g.predicted - g["sem"],
            g.predicted + g["sem"],
            color=color,
            alpha=0.16,
        )
        c.plot(
            g.step,
            g.people,
            marker="o" if name == "ACT" else "s",
            color=color,
            label=name,
            ms=3,
        )
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.axhline(1 / 3, color=REF, ls=":", lw=0.9)
    a.legend(loc="upper left", frameon=False, ncol=2, fontsize=7.5)
    label(a, "Selection by sampling deficit", "Probability", False)
    label(c, "Empirical support", "People", False)
    c.set(ylim=(0, 20), yticks=[0, 5, 10, 15, 19])
    z = data("curve_difference").query("abs(step)<=6")
    b.plot(z.step, z["mean"] * 100, color=INK, lw=1.8)
    b.fill_between(
        z.step,
        (z["mean"] - z["sem"]) * 100,
        (z["mean"] + z["sem"]) * 100,
        color=INK,
        alpha=0.14,
    )
    label(b, "Within-person contrast", "ICT minus ACT (pp)")
    for axis in (a, b, c):
        axis.set(
            xticks=np.arange(-6, 7, 2),
            xlim=(-6.4, 6.4),
            xlabel="Deficit (prior observations)",
        )
    p = (
        data("context_learning")
        .set_index("Metric")
        .loc[["least_top", "least_tie_credit", "quiz_bits_top", "evsi_top"]]
    )
    label(d, "ICT: observed choice shares", "Selected (%)", False)
    points(
        d,
        p.rename(columns={"Estimate": "mean", "Lower": "low", "Upper": "high"}),
        ["Least", "Ties¹", "Quiz bits", "Accuracy"],
        [ICT, ICT, REF, REF],
        scale=100,
    )
    d.axhline(100 / 3, ls=":", color=REF, lw=1)
    d.set_ylim(24, 48)
    finish(
        fig,
        "A_sampling",
        "Means ± 1 SEM. Dotted: chance. Support counts people at each exact deficit. ¹ Fractional least-sampled credit including ties.",
    )


def preference():
    fig, (a, b, c, d) = start(
        "B    Buying information and using it",
        "Postscan purchase choices preceded a 12-question bonus game  /  19 participants",
    )
    z = data("preference").set_index("term")
    label(a, "Information purchases", "Information (%)", False)
    points(
        a,
        z.loc[["cheap", "info", "ict_premium"]],
        ["Cheaper", "Overall", "Costlier"],
        [ICT, INK, ICT],
        scale=100,
    )
    a.set_ylim(0, 85)
    a.axhline(50, color=REF, ls=":", lw=0.9)
    label(b, "Price-balanced trajectory", "Information (%)", False)
    g = z.loc[["q1", "q2", "q3", "q4"]]
    b.plot(range(4), 100 * g["mean"], color=ICT, lw=1)
    points(b, g, ["1–27", "28–54", "55–81", "82–108"], ICT, scale=100)
    b.set_ylim(25, 75)
    b.axhline(50, color=REF, ls=":", lw=0.9)
    label(c, "Paying the premium", "Premium rate (%)", False)
    points(
        c,
        z.loc[["act_premium", "ict_premium"]],
        ["Points", "Information"],
        [ACT, ICT],
        scale=100,
    )
    c.set_ylim(0, 54)
    label(d, "Knowledge at test", "Correct (%)", False)
    points(
        d,
        z.loc[["quiz_first", "quiz_last", "quiz"]],
        ["First 6", "Last 6", "All 12"],
        INK,
        scale=100,
    )
    d.set_ylim(44, 91)
    for level, style in zip([50, 700 / 12, 800 / 12], [":", "--", "-"]):
        d.axhline(level, color=REF, ls=style, lw=0.85)
    finish(
        fig,
        "B_preference",
        "Means ± 1 SEM. Bonus benchmarks: chance (50%, dotted), best side (58%, dashed), fixed deck ordering (67%, solid).",
    )


def striatum():
    fig, (a, b, c, d) = start(
        "C    Relative striatal sensitivity",
        "Full anatomical regions  /  primary regional AR model and complementary FILM trial estimates",
    )
    z = data("regional").query("pair=='both'")
    label(a, "Slopes by game", "Signal (pp / SD)")
    for j, (name, color) in enumerate(zip(["ACT", "ICT"], [ACT, ICT])):
        part = pd.concat(
            [
                z[(z.method == m) & (z.term == r + "_" + name)]
                for m in METHODS
                for r in SHORT[:2]
            ]
        )
        points(
            a,
            part,
            ["VS\nAR", "DS\nAR", "VS\nFILM", "DS\nFILM"],
            color,
            (j - 0.5) * 0.26,
            "os"[j],
        )
    a.set_ylim(-0.24, 0.34)
    legend(a, ["Points", "Surprise"], [ACT, ICT], loc="upper left")
    label(b, "Interaction and estimator gap", "Paired difference")
    points(
        b,
        z[z.term == "interaction"].set_index("method").loc[["ar", "film", "film-ar"]],
        ["AR", "FILM", "FILM − AR"],
        [INK, ALT, REF],
    )
    b.set_ylim(-0.05, 0.35)
    label(c, "Individual interaction spread", "Interaction")
    g = data("paired_distribution")
    for j, (key, col) in enumerate(zip(METHODS, [INK, ALT])):
        lo, q1, median, q3, hi = g[g.method == key].value
        c.vlines(j, lo, hi, color=col)
        c.vlines(j, q1, q3, color=col, lw=12)
        c.plot(j, median, "o", color="white", ms=4)
    c.set(xlim=(-0.5, 1.5), xticks=[0, 1], xticklabels=["AR", "FILM"])
    label(d, "Expectedness: VS minus DS", "Signal (pp / SD)")
    for j, (key, col) in enumerate(zip(METHODS, [INK, ALT])):
        g = data("frequency_controls").query("source==@key").set_index("model")
        points(
            d,
            g.loc[["E", "E_given_FR", "E_given_PFR"]],
            ["Base", "+ history", "+ history\n+ schedule"],
            col,
            (j - 0.5) * 0.2,
            "os"[j],
        )
    d.set_ylim(-0.09, 0.42)
    legend(d, ["AR", "FILM"], [INK, ALT], loc="upper left")
    finish(
        fig,
        "C_striatum",
        "Means ± 1 SEM. Interaction: (VS − DS) points minus (VS − DS) surprise. Spread: 5–95%, thick line IQR, dot median.",
    )


def observer():
    fig, (a, b, c, d) = start(
        "D    Can we recover differences in retention?",
        "Held-person ICT prediction  /  M0 history, M1 fixed, M2 pooled retention, M3 individualized retention",
    )
    z = data("log_scores")
    label(a, "Gain over history and exposure", "Nats / choice")
    for j, (period, col) in enumerate(zip(["both", "second"], [INK, ICT])):
        g = z[z.period == period].set_index("term")
        points(
            a,
            g.loc[["M1-M0", "M2-M0", "M3-M0"]],
            ["M1", "M2", "M3"],
            col,
            (j - 0.5) * 0.24,
            "os"[j],
        )
    a.set_ylim(-0.008, 0.014)
    legend(a, ["Both runs", "Run 2"], [INK, ICT], loc="upper left")
    label(b, "Forecast calibration", "Observed choice (%)", False)
    b.plot([0, 100], [0, 100], ":", color=REF, lw=1)
    for m, col in zip([1, 3], [REF, ICT]):
        z = data("probability_bins").query("model==@m and options>=30")
        b.plot(
            z.expected / z.options * 100,
            z.actual / z.options * 100,
            marker="os"[m == 3],
            ms=4,
            lw=1.3,
            color=col,
            label=f"M{m}",
        )
    b.legend(loc="upper left", frameon=False, ncol=2, fontsize=7.5)
    b.set(xlabel="Predicted choice (%)", xlim=(0, 100), ylim=(0, 100))
    q = data("modulator_qc").query("metric=='r'")
    label(c, "Surprise vs. original observer", "Mean within-run r", False)
    for j, (m, col) in enumerate(zip(["pooled", "mixture"], [REF, ICT])):
        c.bar(
            np.arange(2) + (j - 0.5) * 0.28,
            q[q.model == m]["mean"],
            width=0.26,
            color=col,
            label=["M2", "M3"][j],
        )
    c.set(
        xticks=[0, 1], xticklabels=["Run 1", "Run 2"], ylim=(0, 1.3), yticks=[0, 0.5, 1]
    )
    c.legend(loc="upper right", frameon=False, ncol=2, fontsize=7.5)
    label(d, "Model recovery: best held score", "Injected model", False)
    z = data("recovery")[[f"wins{j}" for j in range(4)]].values
    d.grid(False)
    d.imshow(z, cmap="Blues", aspect="auto", vmin=0, vmax=10)
    for (i, j), v in np.ndenumerate(z):
        d.text(j, i, str(v), ha="center", va="center", color="white" if v > 5 else INK)
    d.set(
        xticks=range(4),
        yticks=range(4),
        xticklabels=["M0", "M1", "M2", "M3"],
        yticklabels=["M0", "M1", "M2", "M3"],
    )
    finish(
        fig,
        "D_observer",
        "Gain ± paired SEM. Calibration bins ≥ 30 options. Recovery: 12 cohorts per row. No adaptive model passed the imaging gate.",
    )


def money():
    fig, (a, b, c, d) = start(
        "E    Monetary feedback as an active reference",
        "19 participants  /  37 monetary windows  /  neutral is a displayed five, not a resting baseline",
    )
    z = data("reference")
    for axis, keys, names, title, colors in [
        (
            a,
            ["ACT", "ICT", "neutral"],
            ["Points", "Letters", "Neutral"],
            "Main games and reference",
            [ACT, ICT, REF],
        ),
        (
            b,
            ["loss", "neutral", "gain"],
            ["Loss", "Neutral", "Gain"],
            "Monetary profile",
            [INK, ALT],
        ),
    ]:
        label(axis, title, "Signal (pp)")
        for j, reg in enumerate(["VS", "DS"]):
            points(
                axis,
                z.query("method=='actual' and roi==@reg").set_index("term").loc[keys],
                names,
                colors if axis == a else colors[j],
                (j - 0.5) * 0.25,
                "os"[j],
            )
        axis.set_ylim((-0.16, 0.81) if axis == a else (-0.54, 1.18))
        legend(
            axis,
            ["VS", "DS"],
            [INK, ALT] if axis == b else [REF, REF],
            loc="upper left",
        )
    for axis, reg in zip([c, d], SHORT):
        label(axis, reg + ": paired reference differences", "Game minus neutral (pp)")
        for j, (k, col) in enumerate(zip(["ACT-neutral", "ICT-neutral"], [ACT, ICT])):
            g = z.query("roi==@reg and term==@k").set_index("method")
            points(
                axis,
                g.loc[["actual", "common075", "money_reml", "money_stamp"]],
                ["Actual", "0.75 s", "REML", "Clock"],
                col,
                (j - 0.5) * 0.25,
                "os"[j],
            )
        axis.set_ylim(-0.15, 0.91)
        legend(axis, ["Points", "Letters"], [ACT, ICT], loc="upper right")
    finish(
        fig,
        "E_money",
        "Means ± 1 SEM. Actual durations are primary. Common duration, restricted AR and alternate monetary clock are sensitivities.",
    )


def representation():
    fig, (a, b, c, d) = start(
        "F    Reproducible patterns and their limits",
        "Independent runs  /  historical labels for revised tests, literal identities for the original templates",
    )
    t = data("registered").query("mask=='original'")
    rows = t.query("family=='rho3' and coding=='identity'")
    label(a, "April: relative template fits", "Difference in fit")
    points(a, rows, ["H1\nStr vs Hip", "H2\nVS vs DS", "H3\nAH vs PH"], INK)
    label(b, "December: within-game similarity", "Points − letters (r)")
    points(
        b,
        t.query("coding=='count_rank' and term=='Q1'").set_index("roi").loc[ROI],
        SHORT,
        INK,
    )
    label(c, "Letter specificity: same − different", "Spatial r difference")
    for j, (mask, col) in enumerate(zip(["original", "tertiles"], [INK, ALT])):
        g = (
            data("registered")
            .query("coding=='count_rank' and mask==@mask and term=='specificI'")
            .set_index("roi")
        )
        points(
            c,
            g.loc[["anterior", "posterior", "PH-AH"]],
            ["AH", "PH", "PH − AH"],
            col,
            (j - 0.5) * 0.26,
            "os"[j],
        )
    c.set_ylim(-0.028, 0.024)
    legend(c, ["Original", "Outer thirds"], [INK, ALT], loc="upper left")
    label(d, "VS: signal-adjusted patterns", "Product per voxel")
    z = data("context_products").query(
        "weights=='shrink' and roi=='ventral' and maps=='adjusted'"
    )
    points(d, z, ["Points", "Letters", "Cross-game"], [ACT, ICT, REF])
    d.set_ylim(-0.005, 0.07)
    finish(
        fig,
        "F_patterns",
        "Means ± 1 SEM. Specificity is a proxy, not a recovered template. A repeatable average pattern need not identify outcomes.",
    )


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#bec5ca",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": "review",
            "font.family": "DejaVu Sans",
        }
    )
    for draw in (exploration, preference, striatum, observer, money, representation):
        draw()
