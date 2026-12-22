"""Render exploratory searchlight maps in common space, with the study ROI outlined."""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
import nibabel as nib
import numpy as np
import pandas as pd

from feedback import check
from group_searchlight import SPACE, template

CROSS = [
    ("affective_to_informative_programmed", "Points to\npredictability"),
    ("informative_to_affective_programmed", "Predictability\nto points"),
    ("affective_to_informative_shift_pp", "Points to\nbelief update"),
    ("informative_to_affective_shift_pp", "Belief update\nto points"),
]
WITHIN = [
    ("within_points", "Points"),
    ("within_programmed", "Predictability"),
    ("within_shift_pp", "Belief update"),
    ("within_surprise_bits", "Surprise"),
    ("within_unique_shift_pp", "Conditional\nbelief update"),
]
INK = "#172438"
MUTED = "#43556a"
RIM = "#ffe776"
CMAP = LinearSegmentedColormap.from_list(
    "signed", ["#1144a4", "#36a6eb", "#f9fbff", "#f87548", "#ac142c"]
)


def figure(folder, group, sample, rows, metric, title, limit):
    dest = group / sample
    summary = pd.read_csv(dest / "summary.tsv", sep="\t").set_index("map")
    n = int(summary.participants.iloc[0])
    minimum = int(summary.required.iloc[0])
    reference = nib.load(template(folder))

    def data(path):
        obj = nib.load(path)
        check(
            obj.shape == reference.shape and np.allclose(obj.affine, reference.affine),
            "Template mismatch",
        )
        return obj.get_fdata()

    brain = reference.get_fdata() > 0.5
    anat = data(folder / f"tpl-{SPACE}_res-02_T1w.nii.gz")
    anatomical = np.where(brain, anat, 0)
    high = np.percentile(anatomical[brain], 99.5) * 1.12
    roi = data(group / "ventral.nii.gz")
    width = 12.0
    height = 2.55 + 2.25 * len(rows)
    fig = plt.figure(figsize=(width, height), facecolor="white")

    def text(x, y, label, size=11, color=INK, weight="normal", **kw):
        fig.text(
            x / width, 1 - y / height, label, fontsize=size, color=color, fontweight=weight, **kw
        )

    text(0.35, 0.47, title, 20, weight="bold")
    text(
        0.35,
        0.81,
        f"FEAT / FILM    |    n = {n}    |    At least {minimum} participants per center    |    4 mm radius",
        11,
        MUTED,
    )
    text(
        11.65,
        0.47,
        "INTERIM" if n < 19 and sample == "available" else sample.replace("_", " ").upper(),
        11,
        "#176956",
        "bold",
        ha="right",
    )
    norm = Normalize(-limit, limit)
    label = "Mean partial r" if metric == "r" else "Mean AUC minus 0.50"
    bar = fig.add_axes([8.9 / width, 1 - 0.85 / height, 2.74 / width, 0.105 / height])
    color = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
    key = fig.colorbar(color, cax=bar, orientation="horizontal", ticks=[-limit, 0, limit])
    key.outline.set_visible(False)
    bar.tick_params(length=0, labelsize=9, colors=MUTED, pad=3)
    text(8.73, 0.83, label, 10, MUTED, ha="right")
    levels = [32, 36, 40, 46, 52]
    for j, z in enumerate(levels):
        x = 2.10 + 1.92 * j
        text(
            x + 0.905,
            1.33,
            f"z = {reference.affine[2, 2] * z + reference.affine[2, 3]:.1f}",
            11,
            MUTED,
            "bold",
            ha="center",
        )
    for i, (name, rowlabel) in enumerate(rows):
        key = f"{name}_{metric}"
        values = data(dest / f"{key}_effect.nii.gz")
        p = data(dest / f"{key}_p_fwe.nii.gz")
        check((p <= 0.05).sum() == summary.loc[key, "passing"], "Mismatch in corrected map")
        top = 1.45 + 2.25 * i
        text(0.32, top + 1.04, rowlabel, 11.5, INK, "bold", va="center", linespacing=1.25)
        for j, z in enumerate(levels):
            x = 2.10 + 1.92 * j
            ax = fig.add_axes([x / width, 1 - (top + 2.16) / height, 1.81 / width, 2.16 / height])
            ax.imshow(
                anatomical[:, :, z].T,
                origin="lower",
                cmap="gray",
                vmin=0,
                vmax=high,
                interpolation="bilinear",
            )
            a = values[:, :, z].T
            # A continuous opacity scale preserves anatomy at small effect sizes.
            opacity = np.minimum(np.nan_to_num(np.abs(a)) / limit, 1.0) ** 0.80
            ax.imshow(
                a,
                origin="lower",
                cmap=CMAP,
                norm=norm,
                interpolation="nearest",
                alpha=opacity * 0.94,
            )
            if roi[:, :, z].any():
                ax.contour(roi[:, :, z].T, levels=[0.5], colors=[RIM], linewidths=1.0)
            if (p[:, :, z] <= 0.05).any():
                ax.contour(
                    (p[:, :, z].T <= 0.05).astype(float),
                    levels=[0.5],
                    colors=["#72ffc6"],
                    linewidths=1.0,
                )
            if i == 0:
                for side, pos in [("L", 0.08), ("R", 0.92)]:
                    ax.text(
                        pos,
                        0.91,
                        side,
                        transform=ax.transAxes,
                        color="white",
                        fontweight="bold",
                        fontsize=9,
                        ha="center",
                    )
            ax.set_xlim(4, 92)
            ax.set_ylim(4, 109)
            ax.set_axis_off()
    first = height - 0.62
    text(
        0.35,
        first,
        "Axial MNI 2009c (mm). Yellow: ventral striatum. Color and opacity encode unthresholded mean effect.",
        10,
        MUTED,
    )
    hits = summary.passing.sum()
    desc = "No center survived" if not hits else "Green outlines mark centers surviving"
    text(
        0.35,
        first + 0.32,
        f"{desc} two-sided correction across locations and all {len(summary)} maps (family-wise p <= .05).",
        10,
        INK,
        "bold",
    )
    return fig


def render(folder, group):
    for sample in ("available", "lower_motion"):
        dest = group / sample
        if not (dest / "summary.tsv").is_file():
            continue
        with PdfPages(dest / "searchlights.pdf") as pdf:
            for rows, measure, title, scale in [
                (CROSS, "r", "Cross-task transfer  /  continuous", 0.075),
                (CROSS, "auc", "Cross-task transfer  /  high vs. low", 0.04),
                (WITHIN, "r", "Within-task prediction", 0.15),
            ]:
                fig = figure(folder, group, sample, rows, measure, title, scale)
                pdf.savefig(fig, dpi=160)
                if rows is CROSS and measure == "r":
                    fig.savefig(dest / "transfer.png", dpi=135)
                plt.close(fig)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("group", type=Path)
    render(**vars(parser.parse_args()))
