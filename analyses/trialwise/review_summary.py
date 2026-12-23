"""Aggregate review checks without exporting participant data or fitted objects."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feedback import check
from manuscript_stats import REGIONS, holm, interval, tsv

REGION_NAMES = dict(
    anterior="Anterior hippocampus",
    posterior="Posterior hippocampus",
    dorsal="Dorsal striatum",
    ventral="Ventral striatum",
    V1V2="Visual cortex (V1/V2)",
)
METRICS = ("average", "difference", "affective", "informative")
SAMPLES = {"coverage80": 0.8, "coverage50": 0.5, "measured": 0, "lower_motion": 0.8}


def compare(group, model, sample):
    # Use paired subjects for each difference, never subtract two group averages.
    results = []
    for mode in ("pooled", "independent"):
        for metric in METRICS:
            col = f"{mode}_{metric}"
            wide = group.pivot(index="subject", columns="roi", values=col)
            per_roi = {roi: wide[roi].dropna() for roi in wide}
            if "V1V2" in wide:
                for roi in REGIONS:
                    per_roi[roi + "_minus_V1V2"] = (wide[roi] - wide.V1V2).dropna()
            for roi, values in per_roi.items():
                results.append(
                    dict(
                        model=model,
                        sample=sample,
                        mode=mode,
                        metric=metric,
                        roi=roi,
                        **interval(values),
                    )
                )
    frame = pd.DataFrame(results)
    anatomical = frame.roi.isin(REGIONS)
    for mode in ("pooled", "independent"):
        for metric in ("average", "difference"):
            keep = anatomical & (frame["mode"] == mode) & (frame.metric == metric)
            check(keep.sum() == 4, "Incomplete anatomical family")
            frame.loc[keep, "holm_four"] = holm(frame.loc[keep, "p"].to_numpy())
        keep = (
            anatomical
            & (frame["mode"] == mode)
            & frame.metric.isin(["affective", "informative"])
        )
        frame.loc[keep, "holm_eight"] = holm(frame.loc[keep, "p"].to_numpy())
    # Two summary endpoints x four paired anatomical-versus-visual comparisons.
    paired = frame.roi.str.endswith("_minus_V1V2") & frame.metric.isin(
        ["average", "difference"]
    )
    if paired.any():
        for mode in ("pooled", "independent"):
            keep = paired & (frame["mode"] == mode)
            check(keep.sum() == 8, "Incomplete control family")
            frame.loc[keep, "holm_eight"] = holm(frame.loc[keep, "p"].to_numpy())
    return frame


def aggregate(frame, motion):
    check(
        not frame.duplicated(["model", "subject", "roi"]).any(),
        "Duplicate subject region",
    )
    frame = frame.copy()
    frame["pooled_average"] = (frame.pooled_affective + frame.pooled_informative) / 2
    summaries = []
    matrices = []
    coverage = []
    for model, d in frame.groupby("model"):
        archive = model == "archive"
        check(
            set(d.subject) == set(motion.subject)
            and len(d) == (4 if archive else 5) * len(motion),
            "Missing subject ROI rows",
        )
        for sample, limit in SAMPLES.items():
            if archive and sample != "measured":
                continue
            g = d if archive else d[d.coverage >= limit]
            if sample == "lower_motion":
                g = g[g.subject.isin(motion.loc[motion.lower_motion, "subject"])]
            summaries.append(compare(g, model, sample))
            for roi, r in g.groupby("roi"):
                desc = dict(sample=sample, model=model, roi=roi, n=len(r))
                if not archive:
                    coverage.append(
                        dict(
                            **desc,
                            minimum=r.coverage.min(),
                            median=r.coverage.median(),
                            maximum=r.coverage.max(),
                            min_voxels=r.voxels.min(),
                            median_voxels=r.voxels.median(),
                            max_removed=(r.masked_voxels - r.voxels).max(),
                        )
                    )
                for mode in ["independent", "pooled"]:
                    for i, j in np.ndindex(8, 8):
                        cell = r[f"{mode}_{i}_{j}"]
                        check(cell.between(-1.000001, 1.000001).all(), "Invalid cell")
                        matrices.append(
                            dict(**desc, mode=mode, row=i, col=j, r=cell.mean())
                        )
    return {
        "rsa": pd.concat(summaries),
        "cells": pd.DataFrame(matrices),
        "coverage": pd.DataFrame(coverage),
    }


def heatmap(cells, model, sample, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    data = cells[(cells.model == model) & (cells["sample"] == sample)]
    cmap = LinearSegmentedColormap.from_list(
        "signed", ["#963909", "#FAFCFB", "#006660"]
    )
    names = [k for k in REGION_NAMES if k in data.roi.unique()]
    labels = (
        ["1", "2", "3", "4", "10", "20", "30", "40"]
        if model == "programmed"
        else list("12341234")
    )
    fig, axes = plt.subplots(2, len(names), figsize=(3.0 * len(names) + 1, 7.95))
    fig.subplots_adjust(
        left=0.062, right=0.985, top=0.84, bottom=0.16, wspace=0.17, hspace=0.21
    )
    for col, roi in enumerate(names):
        region = data[data.roi == roi]
        for row, mode in enumerate(["pooled", "independent"]):
            ax = axes[row, col]
            m = (
                region[region["mode"] == mode]
                .pivot(index="row", columns="col", values="r")
                .to_numpy()
            )
            if row == 0:
                np.fill_diagonal(m, np.nan)
                ax.set_title(
                    f"{REGION_NAMES[roi]}\n" + f"n = {region.n.unique().item()}",
                    size=11,
                )
            check(np.nanmax(abs(m)) <= 0.5, "Increase shared color limit")
            im = ax.imshow(m, vmin=-0.5, vmax=0.5, cmap=cmap)
            ax.set_xticks(range(8), labels, fontsize=8)
            ax.set_yticks(range(8), labels, fontsize=8)
            ax.tick_params(length=0, pad=2)
            if col == 0:
                ax.set_ylabel(
                    ["Pooled runs", "First vs second run"][row],
                    size=11,
                    weight="bold",
                    labelpad=7,
                )
            for i, j in np.ndindex(8, 8):
                val = m[i, j]
                if np.isfinite(val):
                    s = f"{val:.2f}".replace("-0.00", "0.00").replace("0.", ".")
                    ax.text(
                        j,
                        i,
                        s,
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if abs(val) > 0.28 else "#162B3A",
                    )
            ax.axhline(3.5, color="#344757", lw=1.3)
            ax.axvline(3.5, color="#344757", lw=1.3)
            for spine in ax.spines.values():
                spine.set_color("#95A7AD")
    subtitle = {
        "programmed": "programmed letter frequency (%)",
        "count_rank": "retrospective letter rank",
        "archive": "archived objective letter bins",
    }[model]
    title = (
        "Archived first-level Z maps"
        if model == "archive"
        else "Fieldmap-corrected FILM estimates"
    )
    fig.text(
        0.061,
        0.946,
        title + "  |  " + subtitle,
        size=16,
        weight="bold",
        color="#183443",
    )
    fig.text(
        0.061,
        0.904,
        "Both axes: points first, then letters. Below: rows are the first run of each game; columns are the second. Each participant contributes once.",
        size=10,
    )
    fig.colorbar(
        im,
        cax=fig.add_axes([0.065, 0.084, 0.29, 0.018]),
        orientation="horizontal",
        ticks=[-0.5, -0.25, 0, 0.25, 0.5],
    ).ax.tick_params(labelsize=9)
    fig.text(
        0.38,
        0.085,
        "Mean spatial Pearson r before baseline subtraction",
        size=10,
        weight="bold",
    )
    fig.text(
        0.38,
        0.05,
        "Blank cells are self-correlations. Block lines separate games.",
        size=10,
    )
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=220)
    plt.close(fig)


def report(rsa, motion, choices, out):
    out.mkdir(mode=0o700)
    tables = aggregate(tsv(rsa), tsv(motion))
    for key in ["omnibus", "effects", "rates", "participant_profile"]:
        paths = sorted(choices.glob("*/" + key + ".tsv"))
        check(
            len(paths) == (2 if key == "participant_profile" else 10), "Missing model"
        )
        tables[key] = pd.concat([tsv(p) for p in paths])
    for key, table in tables.items():
        table.to_csv(out / (key + ".tsv"), sep="\t", index=False)
    for model, sample in [
        ("programmed", "coverage80"),
        ("programmed", "measured"),
        ("count_rank", "coverage80"),
        ("archive", "measured"),
    ]:
        heatmap(tables["cells"], model, sample, out / f"{model}_{sample}")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rsa", "motion", "choices", "out"):
        parser.add_argument(name, type=Path)
    report(**vars(parser.parse_args()))
