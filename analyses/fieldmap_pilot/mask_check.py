"""Inspect atlas accumbens excluded by the run brain masks, without editing them."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk

from compare import ATLAS_HASH, one, roi_maps
from stage import check


def render(p, atlas, output):
    t1 = sitk.ReadImage(str(p / "anat" / (p.name + "_desc-preproc_T1w.nii.gz")))
    xfm = sitk.ReadTransform(str(one(p / "anat", "*from-MNI*_to-T1w*.h5")))
    fig, axes = plt.subplots(4, 3, figsize=(12, 10.3), facecolor="#101518")
    fig.subplots_adjust(left=0.028, right=0.975, bottom=0.055, top=0.86, wspace=0.06, hspace=0.22)
    fig.text(
        0.03,
        0.95,
        "Accumbens   /   Functional brain mask",
        color="white",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.03,
        0.91,
        "Teal  :  atlas boundary        Coral  :  atlas voxels outside the functional mask",
        color="#B2CCC9",
        fontsize=12,
    )
    for j, title in enumerate(("T1w reference", "Corrected BOLD reference", "Mask exclusions")):
        fig.text(0.03 + j * 0.322, 0.875, title, color="white", fontsize=12, weight="bold")
    references = sorted((p / "func").glob("*space-run_boldref.nii.gz"))
    check(len(references) == 4, "Expected a four-run isolated pilot")
    for i, f in enumerate(references):
        check(nib.aff2axcodes(nib.load(f).affine) == ("L", "A", "S"), "Unexpected orientation")
        stem = f.name.split("_space-run_")[0]
        labels, aligned = roi_maps(xfm, atlas, t1, p / "func", stem, f)
        inside = nib.load(p / "func" / (stem + "_space-run_desc-brain_mask.nii.gz")).get_fdata() > 0
        signal = nib.load(f).get_fdata()
        roi = np.isin(labels, [11, 21])
        check(roi.any(), "No accumbens guide in the slab")
        excluded = roi & ~inside
        z = int(np.argmax((excluded if excluded.any() else roi).sum(axis=(0, 1))))
        x, y = np.round(np.argwhere(roi).mean(axis=0)[:2]).astype(int)

        def view(image, x=x, y=y, z=z):
            return image[x - 17 : x + 18, y - 9 : y + 10, z][::-1].T

        for j, (ax, data) in enumerate(zip(axes[i], (aligned, signal, signal))):
            ax.imshow(
                view(data),
                cmap="gray",
                vmin=0,
                vmax=np.percentile(data[inside], 99.6),
                origin="lower",
                interpolation="bilinear",
            )
            if j == 2:
                tint = np.zeros((*view(excluded).shape, 4))
                tint[view(excluded)] = [1, 0.27, 0.19, 0.8]
                ax.imshow(tint, origin="lower", interpolation="nearest")
            ax.contour(view(roi).astype(float), levels=[0.5], colors=["#55E2DC"], linewidths=1)
            ax.set_axis_off()
            if j == 0:
                key = stem.split("_task-")[1].replace("_run-", " ").title()
                ax.text(
                    0.02,
                    0.94,
                    f"{key}  /  slice {z + 1}",
                    color="white",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=10,
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none"),
                )
            if j == 2:
                ax.text(
                    0.02,
                    0.94,
                    f"{excluded.sum()} of {roi.sum()} excluded across all slices",
                    color="white",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=10,
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none"),
                )
    fig.text(
        0.03,
        0.023,
        "Participant left on page left. Each row shows the slice with most excluded voxels, or largest ROI if none.",
        fontsize=11,
        color="#B2CCC9",
    )
    fig.savefig(output / "mask-check.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("participant_derivatives", "atlas", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check(sha256(args.atlas.read_bytes()).hexdigest() == ATLAS_HASH, "Wrong atlas")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    render(args.participant_derivatives, sitk.ReadImage(str(args.atlas)), args.output)
