"""Anatomical sensitivity using the extremal thirds of each hemisphere's AP extent."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk

from cohorts import groups
from study import roots, KEYS
from pilot import voxels, map_rois, read_bridge, one
from prepare import js, digest
from feedback import check
from summaries import save

SEG = ("anterior", "posterior")


def split(y):
    # 2 mm grid. Mask bounds are the outer faces of the two terminal voxels.
    loc = (y - y.min() + 1) / (y.max() - y.min() + 2)
    return [loc >= 2 / 3, loc < 1 / 3]


def sources(folder, refs):
    source = Path(os.environ["HO_PROB"])
    img = nib.load(source)
    ref = nib.load(refs / "a_hpc.nii.gz")
    np.testing.assert_allclose(img.affine, ref.affine, atol=1e-6)
    check(img.shape[:3] == ref.shape, "FSL grid")
    data = img.get_fdata()
    arrays = np.zeros((2, *ref.shape), bool)
    log = []
    for j, side in zip([8, 18], ["L", "R"]):
        ix = np.argwhere(data[..., j] >= 50)
        x, y, _ = nib.affines.apply_affine(ref.affine, ix).T
        check(np.all(x < 0 if j == 8 else x > 0), "Laterality")
        for a, keep, name in zip(arrays, split(y), SEG):
            a[tuple(ix[keep].T)] = True
            log.append(
                dict(
                    side=side,
                    index=j,
                    third=name,
                    voxels=int(keep.sum()),
                    min_y=y[keep].min(),
                    max_y=y[keep].max(),
                    atlas_hash=digest(source),
                )
            )
    for name, a in zip(SEG, arrays):
        nib.save(
            nib.Nifti1Image(a.astype("u1"), ref.affine), folder / (name + ".nii.gz")
        )
    save("source_thirds", log)


def inputs(s):
    o, w, _, h = roots()
    cache = w / "cache" / s
    files = [Path(k) for k in js(cache / "sources.json")]
    (conf,) = [
        p
        for p in files
        if p.name.endswith("affective_run-01_desc-confounds_timeseries.tsv")
    ]
    (first,) = [
        p
        for p in files
        if str(p).endswith("affective_1.feat/design.mat") and "film24" in p.parts
    ]
    der = conf.parents[1]
    refs = Path(os.environ["REFS"])
    bold = [
        one(der / "func", f"*_task-{t}_run-{i:02}_space-T1w_desc-brain_mask.nii.gz")
        for t, i in KEYS
    ]
    ref = nib.load(bold[0])
    mni = sitk.ReadTransform(
        str(one(der / "anat", "*from-MNI152NLin2009cAsym_to-T1w*.h5"))
    )
    masks = {}
    for k in SEG:
        masks[k] = sitk.ReadImage(str(refs / (k[0] + "_hpc.nii.gz")))
        masks[k + "3"] = sitk.ReadImage(str(o / (k + ".nii.gz")))
    labels = map_rois(
        masks, sitk.ReadImage(str(bold[0])), [mni], read_bridge(one(refs, "*xfm.h5"))
    )
    common = np.logical_and.reduce([voxels(b, ref) > 0 for b in bold])
    feat = [first.parents[1] / f"{t}_{i}.feat" for t, i in KEYS]
    valid = common.copy()
    for run in feat:
        for k in ("mask", "mean_func", "stats/sigmasquareds"):
            valid &= voxels(run / (k + ".nii.gz"), ref) > 0
    grid = np.load(cache / "regions.npz")
    pos = tuple(np.rint(grid["xyz"] / ref.header.get_zooms()[:3]).astype(int).T)
    log = []
    for k in SEG:
        full = labels[k]
        orig = full & valid
        mask = labels[k + "3"]
        use = mask & valid
        check(
            orig.sum() == grid[k].sum() and np.array_equal(orig[pos], grid[k]),
            "Original support",
        )
        check(use.sum() > 20, "Insufficient sensitivity support")
        log.append(
            dict(
                roi=k,
                full=full.sum(),
                kept=orig.sum(),
                fraction=orig.sum() / full.sum(),
                third=mask.sum(),
                usable=use.sum(),
                retention=use.sum() / mask.sum(),
                overlap=(orig & use).sum(),
                dice=2 * (orig & use).sum() / (orig.sum() + use.sum()),
                outside=(use & ~orig).sum(),
            )
        )
    out = o / "thirds" / s
    out.mkdir(exist_ok=True, parents=True)
    union = (labels["anterior3"] | labels["posterior3"]) & valid
    np.savez(out / "regions.npz", **{k: labels[k + "3"][union] for k in SEG})
    for run, (task, i) in zip(feat, KEYS):
        key = f"{task}_{i}"
        n = len(pd.read_csv(cache / (key + ".tsv"), sep="\t"))
        mean = voxels(run / "mean_func.nii.gz", ref)
        maps = []
        for j in range(n):
            p = voxels(run / f"stats/pe{j + 1}.nii.gz", ref)
            if j == 0:
                np.testing.assert_allclose(
                    (100 * p[pos].astype(float) / mean[pos]),
                    np.load(cache / (key + "_24.npy"), mmap_mode="r")[0],
                    atol=2e-5,
                )
            maps.append(100 * p[union].astype(float) / mean[union])
        np.save(out / (key + ".npy"), np.stack(maps))
    print("Completed four runs", flush=True)
    return log


if __name__ == "__main__":
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    o, w, _, h = roots()
    sources(o, Path(os.environ["REFS"]))
    ids = groups()["main"]
    with ProcessPoolExecutor(5) as pool:
        rows = pd.DataFrame(sum(pool.map(inputs, ids), []))
    rows.to_csv(o / "support.tsv", sep="\t", index=False)
    save(
        "mask_overlap",
        [
            dict(roi=k, metric=j, mean=v.mean(), minimum=v.min(), maximum=v.max())
            for k, d in rows.groupby("roi")
            for j, v in d.drop(columns="roi").items()
        ],
    )
