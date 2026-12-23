"""Check Figure 4 with the notebook's Z maps and the methods' coefficient maps."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, ttest_ind

from archive_maps import REGIONS, notebook_masks
from archived_design import MODELS, vest
from feat_queue import save_table
from feedback import check
from regional import LEVELS, contrasts


def summarize(frame):
    check(not frame.duplicated(["subject", "roi", "image", "letters"]).any(), "Duplicate score")
    rows = []
    for (roi, image, letters), data in frame.groupby(["roi", "image", "letters"]):
        points, info = data.points, data.informative
        check(np.isfinite(data[["points", "informative"]]).all().all(), "Undefined trend")
        # The unpaired statistic is for provenance only. Both games are within person.
        rows.append(
            dict(
                roi=roi,
                image=image,
                letters=letters,
                n=len(data),
                points_mean=points.mean(),
                informative_mean=info.mean(),
                points_t=ttest_1samp(points, 0).statistic,
                informative_t=ttest_1samp(info, 0).statistic,
                unpaired_t=ttest_ind(points, info).statistic,
                paired_t=ttest_1samp(points - info, 0).statistic,
            )
        )
    return pd.DataFrame(rows)


def unit_contrasts(matrix):
    check(
        matrix.shape[1] >= 4 and np.array_equal(matrix[:4], np.eye(4, matrix.shape[1])),
        "First four contrasts must select the feedback coefficients",
    )


def coefficients(folder, model, masker, union, reference):
    task, num, suffix = MODELS[model]
    pair = []
    for run in (1, 2):
        feat = folder / f"L1_task-{task}_model-{num}_run-{run:02}{suffix}.feat"
        unit_contrasts(vest(feat / "design.con"))
        stats = feat / "stats"
        # Reproduce the archived interpolation and mask order in this exact environment.
        check_z = masker.transform(str(stats / "zstat1.nii.gz")).ravel()[union]
        np.testing.assert_allclose(check_z, reference[run, 0], atol=1e-6, rtol=0)
        pair.append([masker.transform(str(stats / f"pe{k}.nii.gz")).ravel()[union] for k in LEVELS])
    return np.asarray(pair)


def run(project, maps, brain, out):
    from nilearn.maskers import NiftiMasker

    folders = sorted((project / "derivatives/fsl").glob("sub-*"))
    check(len(folders) == 19, "Check archive cohort")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    masker = NiftiMasker(mask_img=str(brain)).fit()
    masks = notebook_masks(project / "masks", masker)
    union = np.logical_or.reduce(list(masks.values()))
    records = []
    for i, folder in enumerate(folders, 1):
        with np.load(maps / f"{folder.name}.npz") as z:
            for roi, mask in masks.items():
                np.testing.assert_array_equal(z[roi], mask[union])
            pe = {k: coefficients(folder, k, masker, union, z[k]) for k in MODELS}
            for image, pair in [("z", {k: z[k][1:] for k in MODELS}), ("pe", pe)]:
                for roi in REGIONS:
                    for letters in ("letters_other", "letters_subj"):
                        a, b = (pair[k][:, :, z[roi]] for k in ("points", letters))
                        scores = contrasts(a, b)
                        records.append(
                            dict(
                                subject=folder.name,
                                roi=roi,
                                image=image,
                                letters=letters,
                                points=scores["diagonal_trend_affective"],
                                informative=scores["diagonal_trend_informative"],
                            )
                        )
        print("Verified", i, "of", len(folders), flush=True)
    frame = pd.DataFrame(records)
    group = summarize(frame)
    check(len(group) == 16 and group.n.eq(len(folders)).all(), "Incomplete archive")
    save_table(out / "magnitude_participants.tsv", frame)
    save_table(out / "magnitude_summary.tsv", group)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "maps", "brain", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
