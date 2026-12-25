"""Plot and verify a group-only feedback analysis release."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

INK = "#203243"
BLUE = "#18678a"
GREEN = "#007c70"
RED = "#b14d28"
GOLD = "#976c19"
VIOLET = "#73569b"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd5da",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "ytick.major.size": 0,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.titlepad": 12,
        "axes.titlelocation": "left",
    }
)
ROIS = ["ventral", "dorsal", "anterior", "posterior", "V1V2"]
SHORT = ["VS", "DS", "AH", "PH", "V1/V2"]
V = "ventral-anterior"
PAIR = [
    V,
    "str-hip",
    "ventral-dorsal",
    "ventral-posterior",
    "dorsal-anterior",
    "dorsal-posterior",
    "anterior-posterior",
]
PL = ["VS - AH", "Str - Hip", "VS - DS", "VS - PH", "DS - AH", "DS - PH", "AH - PH"]
panel = []
tables = {}


def get(name, **keys):
    if name not in tables:
        tables[name] = pd.read_csv(
            ROOT / "tables" / (name + ".tsv"),
            sep="\t",
            keep_default_na=False,
            na_values=[""],
        )
    d = tables[name]
    for k, v in keys.items():
        d = d[d[k] == v]
    if len(d) != 1:
        raise ValueError((name, keys, len(d)))
    return name, d.index[0]


def value(ref, k):
    name, j = ref
    v = float(tables[name].at[j, k])
    if not np.isfinite(v):
        raise ValueError((name, j, k))
    panel.append(dict(figure=FIG, table=name, row=int(j) + 2, column=k, value=v))
    return v


def start(num, title, note, wide=(1, 1), height=4.9):
    global FIG
    FIG = num
    fig, axes = plt.subplots(
        1, len(wide), figsize=(11.5, height), gridspec_kw={"width_ratios": wide}
    )
    fig.subplots_adjust(top=0.74, bottom=0.21, left=0.1, right=0.97, wspace=0.47)
    fig.text(0.034, 0.9, title, size=17, weight="bold")
    fig.text(0.035, 0.825, note, size=10, color="#465f70")
    return axes


def done(foot):
    fig = plt.gcf()
    fig.text(0.035, 0.042, foot, size=9, color="#435764")
    fig.savefig(OUT / (FIG + ".png"), dpi=150, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(
        OUT / (FIG + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.22,
        metadata={"Creator": None, "CreationDate": None},
    )
    plt.close(fig)


def forest(ax, title, labels, sets, xlabel, lim=None, columns=("mean", "low", "high")):
    ax.set_title(title)
    ax.axvline(0, color="#97adb5", lw=1, zorder=0)
    ax.grid(axis="x", color="#e7edef", lw=0.7)
    ax.set_axisbelow(True)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel(xlabel)
    bounds = []
    for i, (label, color, refs) in enumerate(sets):
        vals = np.array([[value(ref, k) for k in columns] for ref in refs])
        x, lo, hi = vals.T
        bounds.extend([lo.min(), hi.max()])
        y = np.arange(len(labels)) + (i - (len(sets) - 1) / 2) * 0.26
        artist = ax.errorbar(
            x,
            y,
            xerr=np.stack([x - lo, hi - x]),
            fmt=["o", "s", "^"][i],
            label=label,
            color=color,
            ms=5,
            capsize=2,
            lw=1.55,
        )
        np.testing.assert_allclose(artist.lines[0].get_xdata(), x)
        np.testing.assert_allclose(
            np.array(artist.lines[2][0].get_segments())[:, :, 0], vals[:, 1:]
        )
    if lim:
        assert lim[0] <= min(bounds) and lim[1] >= max(bounds), (bounds, lim)
        ax.set_xlim(*lim)
    if len(sets) > 1:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.002),
            ncols=len(sets),
            fontsize=8.5,
            handletextpad=0.25,
            columnspacing=0.8,
            borderaxespad=0,
        )
        ax.set_ylim(len(labels) - 0.5, -1.12)


def reward(roi, k):
    return get("reward", group="screen19", model=24, roi=roi, metric=k)


def transfer(roi, k, direction="both", spec="primary", terms=24, group="screen19"):
    return get(
        "transfer",
        group=group,
        model=terms,
        spec=spec,
        direction=direction,
        roi=roi,
        metric=k,
    )


def rsa(r, k, old=False):
    return get(
        "rsa",
        sample="historical19" if old else "screen19",
        terms=0 if old else 24,
        mask="notebook" if old else "four_runs",
        model="letters_other" if old else "programmed",
        region=r,
        metric=k,
    )


def paper():
    a, b = start(
        "01-feedback",
        "Feedback distributions and the next deck choice",
        "Two alternating runs per game   /   40 scheduled decisions per run   /   19 participants   /   2,769 adjacent pairs",
    )
    a.set_title("A   Feedback per run")
    b.set_title("B   Next choice repeats the deck")
    for j, (task, label, c) in enumerate(
        [("affective", "Points", BLUE), ("informative", "Letters", RED)]
    ):
        x = np.arange(4) + (j - 0.5) * 0.35
        hits = [
            get("counts", group="screen19", task=task, level=k) for k in range(1, 5)
        ]
        vals = np.array([value(h, "median") for h in hits])
        bars = a.bar(x, vals, 0.32, color=c, label=label)
        np.testing.assert_allclose([s.get_height() for s in bars], vals)
        a.bar_label(bars, fmt="%g", padding=3, fontsize=9)
        refs = [
            get("stay_margins", spec="schedule", game=label.lower(), level=k)
            for k in range(1, 5)
        ]
        vals = np.array(
            [
                [value(ref, k) for k in ("equal", "equal_low", "equal_high")]
                for ref in refs
            ]
        )
        y, lo, hi = vals.T
        art = b.errorbar(
            np.arange(4) + (j - 0.5) * 0.12,
            y,
            yerr=[y - lo, hi - y],
            color=c,
            ms=6,
            fmt="o-" if not j else "s--",
            label=label,
            lw=1.6,
            capsize=3,
        )
        np.testing.assert_allclose(art.lines[0].get_ydata(), y)
        np.testing.assert_allclose(
            np.array(art.lines[2][0].get_segments())[:, :, 1], vals[:, 1:]
        )
    a.set_ylim(0, 19)
    b.set_ylim(0, 0.68)
    for ax, unit in [
        (a, "Median count of answered trials"),
        (b, "Equal-person stay probability"),
    ]:
        ax.legend(loc="upper left", ncols=2)
        ax.set_xticks(
            range(4), [f"{k} pt / {10 * k}%" for k in range(1, 5)], fontsize=9
        )
        ax.set_ylabel(unit)
        ax.yaxis.grid(True, color="#e4ebee")
        ax.set_axisbelow(True)
    done(
        "Letter levels are programmed probabilities conditional on deck. Intervals: 95% across participants. Neither level scale measures subjective value."
    )

    a, b = start(
        "02-overlap",
        "Regional feedback responses and task separation",
        "Points (ACT) and letters (ICT)   /   mean response versus implicit baseline   /   independent early and late runs",
    )
    forest(
        a,
        "A   Mean feedback response",
        SHORT,
        [
            (label, c, [reward(r, k) for r in ROIS])
            for k, label, c in [("act", "ACT", BLUE), ("ict", "ICT", RED)]
        ],
        "Trial coefficient (% signal scale)",
    )
    forest(
        b,
        "B   ACT versus ICT pattern distance",
        SHORT,
        [
            (label, c, [reward(r, k) for r in ROIS])
            for k, label, c in [
                ("shrink_centered_task", "All trials", GREEN),
                ("matched", "Count matched", VIOLET),
            ]
        ],
        "Centered crossnobis per voxel",
    )
    done(
        "N = 19. Pointwise 95% t intervals. VS / DS: ventral / dorsal striatum. AH / PH: anterior / posterior hippocampus. V1/V2: acquired slab only."
    )

    a, b = start(
        "03-within",
        "Do outcome patterns generalize to another run?",
        "Train and test on different runs within each game   /   compare pooled and disjoint estimates of game separation",
        wide=(1.45, 1),
        height=5.1,
    )
    mat = np.array(
        [
            [value(reward(r, "within_" + k), "mean") for r in ROIS]
            for k in [
                "points",
                "programmed",
                "experienced",
                "surprise_bits",
                "shift_pp",
            ]
        ]
    )
    a.set_title("A   Within-game prediction  /  partial r")
    img = a.imshow(mat, cmap="RdBu", vmin=-0.12, vmax=0.12, aspect="auto")
    np.testing.assert_allclose(img.get_array(), mat)
    for (i, j), v in np.ndenumerate(mat):
        a.text(
            j,
            i,
            f"{v:+.3f}" if abs(v) >= 0.0005 else "0.000",
            ha="center",
            va="center",
            size=9,
            color="white" if abs(v) > 0.065 else INK,
        )
    a.set_xticks(range(5), SHORT)
    a.set_yticks(
        range(5),
        [
            "ACT points",
            "ICT probability",
            "ICT experience",
            "ICT surprise",
            "ICT update",
        ],
    )
    a.axhline(0.5, c="white")
    plt.gcf().subplots_adjust(left=0.16, wspace=0.37)
    forest(
        b,
        "B   Within minus across games",
        SHORT,
        [
            (label, c, [rsa(r, k) for r in ROIS])
            for k, label, c in [
                ("pooled_D", "Shared runs", RED),
                ("independent_D", "Disjoint runs", BLUE),
            ]
        ],
        "Mean difference in r",
    )
    done(
        "N = 19. Left: signed ridge scores; experience = prior observed fraction on the chosen deck. Right: pointwise 95% t intervals. No equivalence test."
    )

    a, b = start(
        "04-transfer",
        "Cross-game generalization depends on region",
        "P: points with programmed probability   /   U: points with modeled updating   /   T = P minus U",
        height=5.5,
    )
    forest(
        a,
        "A   Transfer by target",
        SHORT,
        [(k, c, [transfer(r, k) for r in ROIS]) for k, c in [("P", BLUE), ("U", RED)]],
        "Bidirectional partial r",
        (-0.15, 0.15),
    )
    forest(
        b,
        "B   Paired regional contrasts in T",
        PL,
        [("T", GREEN, [transfer(r, "T") for r in PAIR])],
        "Difference in T",
        (-0.2, 0.27),
    )
    done(
        "N = 19. Pointwise 95% t intervals. Str - Hip weights the two regions in each structure equally. Targets covary; the contrast does not identify two codes."
    )


def audit():
    a, b, c = start(
        "S1-cells",
        "Run overlap and the original comparisons",
        "Left: revised dorsal striatum, programmed levels   /   Right: historical maps and historical 19 only",
        wide=(1, 1, 1.55),
        height=4.7,
    )
    plt.gcf().subplots_adjust(wspace=0.55)
    for ax, mode in [(a, "pooled"), (b, "independent")]:
        mat = np.array(
            [
                [
                    value(
                        get(
                            "cells",
                            roi="dorsal",
                            model="programmed",
                            mode=mode,
                            row=i,
                            col=j,
                        ),
                        "r",
                    )
                    for j in range(8)
                ]
                for i in range(8)
            ]
        )
        if ax is a:
            np.fill_diagonal(mat, np.nan)
        im = ax.imshow(mat, cmap="RdBu", norm=TwoSlopeNorm(0, vmin=-0.08, vmax=0.45))
        np.testing.assert_allclose(im.get_array().filled(np.nan), mat, equal_nan=True)
        ax.set_xticks([1.5, 5.5], ["ACT", "ICT"])
        ax.set_yticks([1.5, 5.5], ["ACT", "ICT"])
        ax.set_title("A   Pooled" if ax is a else "B   Early vs late")
        ax.axhline(3.5, c=INK, lw=1)
        ax.axvline(3.5, c=INK, lw=1)
    plt.gcf().colorbar(
        im,
        ax=[a, b],
        orientation="horizontal",
        fraction=0.06,
        pad=0.18,
        label="Pattern correlation",
        ticks=[-0.08, 0, 0.2, 0.4],
    )
    forest(
        c,
        "C   ACT minus ICT consistency",
        ["Level 2", "Pooled", "Disjoint", "Decline"],
        [
            (
                label,
                color,
                [
                    rsa(r, k, True)
                    for k in ["level2_G", "pooled_G", "independent_G", "change_G"]
                ],
            )
            for label, r, color in [("DS", "dorsal", BLUE), ("VS", "ventral", RED)]
        ],
        "Difference in r",
    )
    done(
        "Levels increase within each block. White diagonal in A: self-correlations excluded. Decline = paired pooled minus disjoint; pointwise 95% t intervals."
    )

    a, b, c = start(
        "S2-recovery",
        "When unequal frequency changes the answer",
        "Conditional simulations   /   dorsal striatum   /   2,000 groups per cell   /   19 people per group",
        wide=(1.2, 1, 1),
        height=5.2,
    )
    plt.gcf().subplots_adjust(left=0.125, wspace=0.57)
    a.set_title("A   Archived designs: no signal")
    specs = [
        "original",
        "shuffled",
        "balanced",
        "observed_skew",
        "reverse",
        "both_skew",
    ]
    for i, (k, col) in enumerate([("prediction", RED), ("mean", BLUE)]):
        refs = [get("counter", scenario=s, metric="pooled_G") for s in specs]
        y = np.arange(6) + (i - 0.5) * 0.25
        x = np.array([value(ref, k) for ref in refs])
        err = (
            np.zeros(6)
            if i == 0
            else np.array([value(ref, "sd") * 1.96 for ref in refs])
        )
        art = a.errorbar(
            x,
            y,
            xerr=err,
            fmt="s" if not i else "o",
            ms=4,
            color=col,
            label="Predicted" if not i else "Simulated",
        )
        np.testing.assert_allclose(art.lines[0].get_xdata(), x)
        np.testing.assert_allclose(
            np.array(art.lines[2][0].get_segments())[:, :, 0],
            np.stack([x - err, x + err], axis=1),
        )
    a.set_yticks(
        range(6),
        ["Original", "Shuffled", "Balanced", "ICT skew", "ACT skew", "Both skew"],
    )
    a.set_ylim(5.5, -1.2)
    a.axvline(0, c="#a7b8c1", lw=1, ymax=0.86)
    a.set_xlabel("Pooled G")
    a.legend(
        ncols=2, fontsize=8, loc="upper center", columnspacing=0.6, handletextpad=0.2
    )
    b.set_title("B   Revised: stable games")
    c.set_title("C   Revised: equal strength")
    for ax, values in [
        (b, [0.025, 0.05, 0.075, 0.1, 0.15]),
        (c, [0.25, 0.5, 1.0, 2.0]),
    ]:
        for label, metric, color in (
            [("Disjoint D", "D", BLUE), ("Distance", "cv_game", RED)]
            if ax is b
            else [("Diagonal r", "diagonal_r", BLUE), ("Energy", "cv_energy", RED)]
        ):
            refs = [
                get(
                    "weak",
                    design="revised_GLS",
                    signal="game",
                    size=k,
                    roi="DS",
                    method="disjoint",
                    metric=metric,
                )
                if ax is b
                else get(
                    "diagonal",
                    roi="dorsal",
                    rule="all",
                    game="ICT",
                    signal="distinct",
                    psc=k,
                    metric=metric,
                )
                for k in values
            ]
            y, lo, hi = np.array(
                [
                    [value(ref, k) for k in ["reject", "mc_low", "mc_high"]]
                    for ref in refs
                ]
            ).T
            art = ax.errorbar(
                values,
                y,
                yerr=np.maximum([y - lo, hi - y], 0),
                fmt="o-" if color == BLUE else "s--",
                label=label,
                c=color,
                ms=4,
                capsize=2,
            )
            np.testing.assert_allclose(art.lines[0].get_ydata(), y)
            np.testing.assert_allclose(
                np.array(art.lines[2][0].get_segments())[:, :, 1],
                np.stack([lo, hi], axis=1),
                atol=1e-12,
            )
        ax.set_ylim(-0.04, 1.19)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.legend(
            fontsize=8,
            loc="upper center",
            ncols=2,
            columnspacing=0.6,
            handletextpad=0.2,
        )
        ax.axhline(0.05, c="#879ba7", lw=1, ls=":")
        ax.set_xlabel("RMS / map error" if ax is b else "RMS (% signal scale)")
        ax.set_ylabel("Rejection rate")
    done(
        "A: spread = 1.96 simulation SD. B: detection of a real distinction. C: spurious frequency trend. B/C: Wilson 95% Monte Carlo intervals; dotted line = .05."
    )

    a, b = start(
        "S3-directions",
        "Two directions of transfer",
        "Train on one run, score on each run of the other game   /   regional differences use paired participant values",
        height=5.5,
    )
    for ax, k, label in [
        (a, "P", "A   Points and probability"),
        (b, "U", "B   Points and updating"),
    ]:
        forest(
            ax,
            label,
            SHORT + ["VS - AH", "Str - Hip"],
            [
                (lab, color, [transfer(r, k, d) for r in ROIS + [V, "str-hip"]])
                for lab, d, color in [
                    ("ACT trained", "ACT", BLUE),
                    ("ICT trained", "ICT", RED),
                ]
            ],
            "Partial r or difference",
            (-0.22, 0.22),
        )
    done(
        "Pointwise 95% t intervals across 19 participants. Training directions reuse the same maps and are not independent replications."
    )

    a, b = start(
        "S4-alternatives",
        "How specific is the regional contrast?",
        "VS minus AH   /   observed transfer and alternative single-signal generators   /   no fitted model selection",
        height=5.6,
    )
    labels = [
        "Noise",
        "P only",
        "Update only",
        "Signed axis",
        "Prior only",
        "Same sign",
        "Independent",
    ]
    names = ["probability", "updating", "axis", "prior", "same", "independent"]
    refs = [
        get("axis", model="noise", amplitude=0, roi=V, direction="both", metric="T")
    ] + [
        get("weak_axis", model=k, amplitude=0.015, roi=V, direction="both", metric="T")
        for k in names
    ]
    forest(
        a,
        "A   Simulated contrasts",
        labels,
        [("model", BLUE, refs)],
        "Simulated difference in T",
        columns=("mean", "q025", "q975"),
    )
    a.axvline(value(transfer(V, "T"), "mean"), c=RED, ls="--")
    items = [
        transfer(V, k) for k in ["T", "common", "orthogonal", "P_net", "U_net"]
    ] + [
        transfer(V, "T", spec="matched"),
        transfer(V, "T", terms=6),
        get("challenges", metric="T", roi=V, spec="early_late"),
    ]
    forest(
        b,
        "B   Observed checks",
        [
            "T",
            "Signed axis",
            "Other axis",
            "P given U",
            "U given P",
            "Equal voxels",
            "Six motion",
            "Early vs late",
        ],
        [("Observed", GREEN, items)],
        "Partial r contrast",
        (-0.19, 0.33),
    )
    done(
        "A: 95% simulation ranges; dashed = observed T. RMS = .015 trial error, opposite signs imposed in rows 2-5. B: pointwise 95% t intervals."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release", type=Path)
    ROOT = cli.parse_args().release
    OUT = ROOT / "figures"
    OUT.mkdir(exist_ok=True)
    paper()
    audit()
    df = pd.DataFrame(panel)
    for name, d in df.groupby("table"):
        src = pd.read_csv(
            ROOT / "tables" / (name + ".tsv"),
            sep="\t",
            keep_default_na=False,
            na_values=[""],
        )
        np.testing.assert_allclose(
            [float(src.at[r.row - 2, r.column]) for r in d.itertuples()],
            d.value,
            rtol=0,
            atol=0,
        )
    df.to_csv(OUT / "plotted.tsv", index=False, sep="\t")
    print("Checked", len(df), "source values")
