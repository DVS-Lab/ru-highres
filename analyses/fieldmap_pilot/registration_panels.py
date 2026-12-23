"""Plot brain-only anatomical and functional overlays on matched sections."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter

from compare import one, voxels
from slab_registration import anatomical_reference, load_runs
from stage import check


def anatomy(path, ref, nearest=False):
    image = sitk.ReadImage(str(path))
    mode = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear
    res = sitk.Resample(image, ref, sitk.Transform(), mode, 0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(res).T


def panel_data(main, guess, converted, sub, geometry):
    runs = load_runs(main, guess, converted, sub)
    anat, ref, grid, roi = anatomical_reference(main, runs)
    check(nib.aff2axcodes(grid.affine) == ("R", "A", "S"), "Check display orientation")
    mask = anatomy(one(anat, "*desc-brain_mask.nii.gz"), ref, True) > 0
    t1 = anatomy(one(anat, "*desc-preproc_T1w.nii.gz"), ref) * mask
    t1 /= np.percentile(t1[mask], 99.8)
    wm = gaussian_filter(anatomy(one(anat, "*label-WM_probseg.nii.gz"), ref), 0.55)
    table = pd.read_csv(geometry, sep="\t")
    for r, row in zip(runs, table.itertuples(), strict=True):
        check(r["label"] == row.scan and roi.sum() == row.total, "Unexpected report")
        r["fraction"] = row.retained / row.total
        r["offset"] = row.offset_mm
        base = r["func"] / (r["stem"] + "_space-T1w_boldref.nii.gz")
        epi = voxels(base, grid)
        epi /= np.percentile(epi[mask & (epi > 0)], 99.7)
        native = r["bold"]

        # Distance to the inferior plane is affine; extend it beyond the acquired slab.
        def height(p):
            lps = ref.TransformIndexToPhysicalPoint(p)
            return (
                native.TransformPhysicalPointToContinuousIndex(
                    r["transform"].TransformPoint(lps)
                )[2]
                + 0.5
            )

        h = height((0, 0, 0))
        gradient = np.array(
            [height(tuple(v)) - h for v in np.eye(3, dtype=int).tolist()]
        )
        plane = h + np.einsum("i,ijkl->jkl", gradient, np.indices(roi.shape))
        inside = (plane >= 0) & (plane < native.GetSize()[2])
        check(inside[roi].sum() == row.in_volume, "Incorrect slice plane")
        r.update(plane=plane, inside=inside, epi=epi * mask)
    return dict(sub=sub, t1=t1, roi=roi, wm=wm, runs=runs, spacing=ref.GetSpacing())


INK = "#132d39"
TEAL = "#58efdc"
GOLD = "#ffd146"
RED = "#ff735c"


def draw(ax, data, run, axis, section, limits, overlay=True):
    def cut(v):
        return np.take(v, section, axis=axis).T

    t1, roi, wm = [cut(data[k]) for k in ("t1", "roi", "wm")]
    inside, plane, epi = [cut(run[k]) for k in ("inside", "plane", "epi")]
    h, w = t1.shape
    aspect = np.delete(data["spacing"], axis)
    layer = np.where(inside, epi, t1 * 0.54) if overlay else t1
    ax.imshow(
        layer,
        cmap="gray",
        origin="lower",
        vmin=0,
        vmax=1,
        interpolation="bilinear",
        aspect=aspect[1] / aspect[0],
    )
    if overlay:
        ax.contour(
            np.ma.masked_where(~inside, wm),
            levels=[0.48],
            colors=TEAL,
            linewidths=0.5,
            alpha=0.88,
        )
    if plane.min() < 0 < plane.max():
        ax.contour(plane, levels=[0], colors=GOLD, linewidths=1.45)
    if roi.any():
        color = np.zeros((h, w, 4))
        color[roi] = [1, 0.22, 0.12, 0.32]
        ax.imshow(
            color, origin="lower", interpolation="nearest", aspect=aspect[1] / aspect[0]
        )
        ax.contour(roi.astype(float), levels=[0.5], colors=RED, linewidths=1.0)
    ax.set(xlim=limits[:2], ylim=limits[2:])
    ax.set_facecolor("black")
    ax.set_axis_off()


def figure(data, out, detail):
    rows = 3 if detail else len(data)
    n = 6 if detail else 4
    fig, axs = plt.subplots(rows, n, figsize=(18, 9.4) if detail else (13, 7.3))
    fig.subplots_adjust(
        left=0.105, right=0.98, top=0.795, bottom=0.145, hspace=0.17, wspace=0.028
    )
    title = (
        data[0]["sub"] + "   /   Six-run registration"
        if detail
        else "Anterior hippocampus   /   Registration check"
    )
    fig.text(0.025, 0.932, title, fontsize=21, fontweight="bold", color=INK)
    for x, label, col in [
        (0.026, "T1 white-matter contour", "#008579"),
        (0.335, "Lower slice boundary", "#ba8100"),
        (0.635, "Anterior hippocampus", "#ca4435"),
    ]:
        fig.text(x, 0.867, label, color=col, fontsize=12.5, fontweight="bold")
    for idx, d in enumerate(data):
        roi = d["roi"]
        x = int(roi.sum((1, 2)).argmax())
        y = int(roi.sum((0, 2)).argmax())
        z = int(np.round(np.argwhere(roi)[:, 2].mean()))
        runs = d["runs"] if detail else [d["runs"][i] for i in (0, 3, 4, 5)]
        for j, r in enumerate(runs):
            if not idx:
                axs[0, j].set_title(
                    r["label"], fontsize=13.5, fontweight="bold", color=INK, pad=6
                )
            horizontal = roi.shape[0] / 2
            coronal = (horizontal - 39, horizontal + 39, z - 15, z + 29)
            draw(axs[idx, j], d, r, 1, y, coronal)
            if detail:
                draw(axs[1, j], d, r, 0, x, (y - 48, y + 38, z - 15, z + 29))
                draw(axs[2, j], d, r, 1, y, coronal, False)
            ax = axs[-1 if detail else idx, j]
            ax.text(
                0.5,
                -0.095,
                f"{100 * r['fraction']:.1f}%  |  {r['offset']:+.1f} mm",
                ha="center",
                transform=ax.transAxes,
                fontsize=11,
                color=INK,
                fontweight="bold",
            )
        labels = ["Coronal", "Sagittal", "T1 only"] if detail else [d["sub"]]
        for k, label in enumerate(labels):
            ax = axs[k if detail else idx, 0]
            ax.text(
                -0.06,
                0.5,
                label,
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=12,
                color=INK,
                fontweight="bold",
            )
    fig.text(
        0.025,
        0.070,
        "EPI inside the slab; dimmed T1 outside. Coronal: participant left on image left. Percentages use the full bilateral ROI.",
        size=11,
        color=INK,
    )
    fig.text(
        0.025,
        0.032,
        "Offsets show the scanner prescription relative to the first run, not head motion. Positive values indicate a higher slab.",
        size=11,
        color=INK,
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("main", "guess", "converted", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument(
        "--pair",
        action="append",
        nargs=2,
        required=True,
        metavar=("SUBJECT", "QC_FOLDER"),
    )
    a = cli.parse_args()
    a.out.mkdir(mode=0o700)
    data = []
    for sub, folder in a.pair:
        d = panel_data(a.main, a.guess, a.converted, sub, Path(folder) / "geometry.tsv")
        figure([d], a.out / (d["sub"] + ".png"), True)
        data.append(d)
    if len(data) > 1:
        figure(data, a.out / "registration.png", False)
