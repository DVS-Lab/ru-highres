"""Replay the historical mask convention on private archived FEAT Z maps."""

import argparse
import hashlib
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from archived_design import MODELS, setting
from feedback import check

REGIONS = {
    "anterior": "a_hpc",
    "posterior": "p_hpc",
    "dorsal": "executive_7sub",
    "ventral": "limbic_7sub",
}


def notebook_masks(folder, masker):
    from nilearn.image import resample_to_img

    masks = {}
    for roi, name in REGIONS.items():
        # Reproduce the two continuous resamplings, including the intermediate
        # slab. This is deliberately NOT an anatomical registration.
        slab = resample_to_img(str(folder / f"{name}.nii.gz"), str(folder / "bg_image.nii"))
        masks[roi] = np.nan_to_num(masker.transform(slab).ravel()) >= 0.95
        check(masks[roi].sum() > 2, "Empty historical ROI")
    return masks


def sources(folder, model):
    task, num, suffix = MODELS[model]
    runs = [folder / f"L1_task-{task}_model-{num}_run-{r:02}{suffix}.feat" for r in (1, 2)]
    pooled = folder / f"L2_task-{task}_model-{num}{suffix}.gfeat"
    design = (pooled / "design.fsf").read_text()
    check(int(setting(design, "fmri(multiple)")) == 2, "Expected exactly two runs")
    for i, run in enumerate(runs, 1):
        source = Path(setting(design, f"feat_files({i})"))
        check(source.parts[-2:] == run.parts[-2:], "Level-two source mismatch")
    for level in range(1, 5):
        yield 0, level, pooled / f"cope{level}.feat", 1
    for i, run in enumerate(runs, 1):
        for level in range(1, 5):
            yield i, level, run, level


def extract(folder, masker, rois, out):
    from nilearn.image import resample_to_img

    brain = masker.mask_img_
    domain = brain.get_fdata() > 0
    union = np.logical_or.reduce(list(rois.values()))
    vectors = {name: mask[union] for name, mask in rois.items()}
    records = []
    for model in MODELS:
        support = {}
        maps = np.empty((3, 4, union.sum()))
        for run, level, feat, number in sources(folder, model):
            path = feat / f"stats/zstat{number}.nii.gz"
            image = nib.load(path)
            check(len(image.shape) == 3 and np.isfinite(image.get_fdata()).all(), "Bad Z image")
            mask = nib.load(feat / "mask.nii.gz")
            if feat not in support:
                resliced = resample_to_img(mask, brain, interpolation="nearest")
                support[feat] = resliced.get_fdata()[domain][union] > 0
            check(
                mask.shape == image.shape and np.allclose(mask.affine, image.affine),
                "Grid mismatch",
            )
            maps[run, level - 1] = masker.transform(image).ravel()[union]
            records.append(
                dict(
                    subject=folder.name,
                    model=model,
                    run=run,
                    level=level,
                    z_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    grid=" ".join(map(str, image.affine.ravel())),
                )
            )
        check(not np.array_equal(maps[1], maps[2]), "Duplicated runs")
        vectors[model] = maps
        vectors[model + "_support"] = np.logical_and.reduce(list(support.values()))
    np.savez(out / f"{folder.name}.npz", **vectors)
    return records


def main(project, brain_mask, out, workers):
    from concurrent.futures import ThreadPoolExecutor
    from nilearn.maskers import NiftiMasker

    folders = sorted((project / "derivatives/fsl").glob("sub-*"))
    check(len(folders) == 19, "Check historical cohort")
    out.mkdir(mode=0o700)

    def masker():
        return NiftiMasker(mask_img=str(brain_mask)).fit()

    rois = notebook_masks(project / "masks", masker())
    print({k: int(v.sum()) for k, v in rois.items()}, flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(extract, f, masker(), rois, out) for f in folders]
        for job in jobs:
            rows.extend(job.result())
            print(len(rows), flush=True)
    pd.DataFrame(rows).to_csv(out / "maps.tsv", index=False, sep="\t")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("brain_mask", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    main(**vars(parser.parse_args()))
