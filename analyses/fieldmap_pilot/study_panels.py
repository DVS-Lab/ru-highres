"""Show mask exclusions for the archived striatal ROIs, using matched slices."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk

from compare import one, voxels
from roi_audit import load_rois, map_rois, read_bridge
from stage import check


def slices(roi, mask):
    area = roi.sum(axis=(0, 1))
    loss = (roi & ~mask).sum(axis=(0, 1))
    order = np.lexsort((-area, -loss))
    first = order[0]
    other = [z for z in order if abs(z - first) >= 2 and area[z] > 0]
    check(other, "Need two separated slices containing this ROI")
    return first, other[0]


def render(p, masks, atlas, bridge, probes, dest):
    check(not dest.exists(), "Choose a new output path")
    mni = sitk.ReadTransform(str(one(p / "anat", "*from-MNI152NLin2009cAsym_to-T1w*.h5")))
    rois = load_rois(masks, atlas)
    fig, axes = plt.subplots(4, 4, figsize=(15, 10.5), facecolor="#0d171a")
    fig.subplots_adjust(top=0.836, left=0.035, right=0.978, bottom=0.075, wspace=0.035, hspace=0.23)
    fig.text(
        0.035,
        0.944,
        "Striatal coverage   /   Informative run 01",
        fontsize=21,
        weight="bold",
        color="white",
    )
    fig.text(
        0.035,
        0.905,
        "Teal: study ROI    /    Coral: excluded ROI voxels    /    Gold: functional mask edge",
        color="#c4d9dc",
        fontsize=13,
    )
    for j, t in enumerate(
        ["Anatomical reference", "fMRIPrep mask", "Lower threshold", "Padded reference"]
    ):
        fig.text(0.035 + 0.238 * j, 0.875, t, fontsize=13, color="#c4d9dc", weight="bold")
    key = "task-informative_run-01"
    stem = p.name + "_" + key
    folder = p / "func"
    ref = folder / (stem + "_space-run_boldref.nii.gz")
    q = probes / key
    target = sitk.ReadImage(str(ref))
    xfm = sitk.ReadTransform(str(one(folder, stem + "_from-run_to-T1w*.txt"))).GetInverse()
    native = map_rois(rois, target, [mni, xfm], read_bridge(bridge))
    t1 = sitk.ReadImage(str(p / "anat" / (p.name + "_desc-preproc_T1w.nii.gz")))
    anat = sitk.GetArrayFromImage(
        sitk.Resample(t1, target, xfm, sitk.sitkLinear, 0, sitk.sitkFloat32)
    ).T
    image = nib.load(ref)
    check(nib.aff2axcodes(image.affine) == ("L", "A", "S"), "Orientation")
    bold = image.get_fdata()
    extended = nib.load(q / "extended.nii.gz")
    check(np.array_equal(extended.dataobj[:, :, 13:43], bold), "Grid")

    def get(f):
        return voxels(f, image) > 0

    base = get(folder / (stem + "_space-run_desc-brain_mask.nii.gz"))
    lower = get(q / "lower_mask.nii.gz") & get(q / "lower_afni.nii.gz")
    strip = voxels(q / "strip_mask.nii.gz", extended)[:, :, 13:43] > 0
    pad = strip & get(q / "padded_afni.nii.gz")
    for i, region in enumerate(["ventral", "dorsal"]):
        roi = native[region]
        for k, z in enumerate(slices(roi, base)):
            x, y = np.round(np.argwhere(roi[:, :, z]).mean(axis=0)).astype(int)
            crop = (slice(x - 26, x + 27), slice(y - 14, y + 15), z)
            for j, mask in enumerate([None, base, lower, pad]):
                ax = axes[2 * i + k, j]
                ax.set_axis_off()
                a = anat if not j else bold
                ax.imshow(
                    a[crop][::-1].T,
                    cmap="gray",
                    origin="lower",
                    interpolation="bilinear",
                    vmin=0,
                    vmax=np.percentile(a[base], 99.8),
                )
                ax.contour(
                    roi[crop][::-1].T.astype(float), [0.5], colors=["#3aece2"], linewidths=0.95
                )
                if j:
                    excluded = roi & ~mask
                    rgba = np.zeros((29, 53, 4))
                    rgba[excluded[crop][::-1].T] = [1, 0.24, 0.1, 0.81]
                    ax.imshow(rgba, origin="lower", interpolation="nearest")
                    if not mask[crop].all():
                        ax.contour(
                            mask[crop][::-1].T.astype(float),
                            [0.5],
                            colors=["#fcbd55"],
                            linewidths=1.25,
                        )
                    label = f"{excluded.sum()} of {roi.sum()} excluded"
                else:
                    label = f"{region.title()} striatum   /   slice {z + 1}"
                ax.text(0.01, 1.03, label, transform=ax.transAxes, color="white", fontsize=11)
    fig.text(
        0.035,
        0.029,
        "Counts use all slices. Slices selected by baseline exclusions. Same corrected BOLD image across masks. Participant left on page left.",
        color="#c4d9dc",
        fontsize=11,
    )
    fig.savefig(dest, dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("p", "masks", "atlas", "bridge", "probes", "dest"):
        parser.add_argument(name, type=Path)
    render(**vars(parser.parse_args()))
