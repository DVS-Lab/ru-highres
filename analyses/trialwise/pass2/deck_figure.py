"""Aggregate figure separating model learning, behavior and neural alignment."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from bridge_figure import draw, TEAL, ORANGE, INDIGO, INK


def figure(root):
    def get(name):
        return pd.read_csv(root / f"tables/{name}.tsv", sep="\t")

    learning = get("learning").set_index(["metric", "period"])
    spec = (
        get("specificity")
        .query("target=='axis' and method=='cosine' and metric=='shift'")
        .set_index("roi")
    )
    models = (
        get("models").query("spec=='adjusted' and roi=='difference'").set_index("model")
    )
    replay = get("replay").set_index("metric")
    strategy = (
        get("strategy")
        .query("spec=='rich' and task=='ICT' and period=='overall'")
        .iloc[0]
    )
    fig, ax = plt.subplots(2, 2, figsize=(13.6, 9.3))
    fig.subplots_adjust(
        top=0.81, left=0.16, right=0.925, bottom=0.16, wspace=0.88, hspace=0.65
    )
    fig.text(
        0.04,
        0.94,
        "Does the neural pattern change with deck experience?",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.04,
        0.89,
        "19 participants   |   Two letter runs per person   |   Group estimates and pointwise 95% intervals",
        fontsize=12,
        color=INK,
    )
    draw(
        ax[0, 0],
        [
            (label, learning.loc["forecast_P", k], TEAL)
            for label, k in [
                ("First letter run", "early"),
                ("Second letter run", "late"),
                ("Paired change", "change"),
            ]
        ],
        "A    Observer model",
        (0, 0.9),
        [0, 0.2, 0.4, 0.6, 0.8],
        "Forecast vs. programmed probability (partial r)",
    )
    draw(
        ax[0, 1],
        [
            (label, learning.loc["difference_P", k], INDIGO)
            for label, k in [
                ("First letter run", "early"),
                ("Second letter run", "late"),
                ("Paired change", "change"),
            ]
        ],
        "B    Point-trained readout",
        (-0.22, 0.29),
        [-0.2, -0.1, 0, 0.1, 0.2],
        "Probability alignment, VS minus AH",
    )
    draw(
        ax[1, 0],
        [
            ("Observed choices", strategy, TEAL),
            ("Shuffled letters", replay.loc["increment"], ORANGE),
        ],
        "C    Choice prediction",
        (-0.002, 0.06),
        [0, 0.02, 0.04, 0.06],
        "Gain from adding information value (bits/choice)",
    )
    draw(
        ax[1, 1],
        [
            (label, models.loc[k], INDIGO)
            for label, k in [
                ("Programmed", "programmed"),
                ("Observer forecast", "prior"),
                ("Restart forecast", "reset"),
                ("Surprise", "surprise"),
                ("Belief shift", "shift"),
                ("Combined model", "joint"),
            ]
        ],
        "D    Held-out people",
        (-0.014, 0.024),
        [-0.01, 0, 0.01, 0.02],
        "Fraction of readout variance predicted",
    )
    fig.text(
        0.04,
        0.076,
        "A: Model forecasts use preceding draws only. B: The same point-trained predictors are applied to both letter runs. VS = ventral striatum; AH = anterior hippocampus.",
        fontsize=10,
        color=INK,
    )
    fig.text(
        0.04,
        0.047,
        "C: Orange shows the mean and central 95% range across 500 simulated histories with the actual choices fixed. D: Negative scores indicate worse fit than zero.",
        fontsize=10,
        color=INK,
    )
    for ext in ("pdf", "png"):
        fig.savefig(root / f"deck-learning.{ext}", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(13.2, 5.4))
    fig.subplots_adjust(top=0.73, left=0.17, right=0.92, bottom=0.23, wspace=0.86)
    fig.text(
        0.04,
        0.9,
        "Timing and anatomical specificity",
        fontsize=20,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.04,
        0.825,
        "Same-half minus opposite-half alignment   |   Spatial cosine   |   Pointwise 95% intervals",
        fontsize=12,
        color=INK,
    )
    draw(
        ax[0],
        [
            (label, spec.loc[k], TEAL)
            for label, k in [
                ("Ventral striatum", "ventral"),
                ("Anterior hippocampus", "anterior"),
                ("Dorsal striatum", "dorsal"),
                ("Posterior hippocampus", "posterior"),
                ("Acquired V1/V2", "V1V2"),
            ]
        ],
        "A    Signed changes by region",
        (-0.08, 0.112),
        [-0.05, 0, 0.05, 0.1],
        "Change in spatial cosine",
    )
    tests = (
        get("timing_pairs")
        .query("method=='cosine' and metric=='shift'")
        .set_index("contrast")
    )
    draw(
        ax[1],
        [
            (label, tests.loc[k], INDIGO)
            for label, k in [
                ("Other regional pair", "regional"),
                ("Absolute error", "unsigned"),
                ("Orthogonal axis", "orthogonal"),
                ("Reaction time", "rt"),
                ("Trial position", "time"),
                ("Displacement", "fd"),
                ("Feedback mean", "mean"),
            ]
        ],
        "B    Direct differences",
        (-0.035, 0.075),
        [-0.02, 0, 0.02, 0.04, 0.06],
        "Focal timing change minus control",
    )
    fig.text(
        0.04,
        0.057,
        "B: The focal score is half the VS minus AH difference. The comparison pair is dorsal striatum minus posterior hippocampus, scaled identically.",
        fontsize=10,
        color=INK,
    )
    for ext in ("pdf", "png"):
        fig.savefig(root / f"timing-controls.{ext}", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    figure(parser.parse_args().root)
