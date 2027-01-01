"""Six exploratory group maps from released FILM feedback beta series.

Use the trialwise environment, C++11 and one thread per numerical library.
Put trialwise, pass2, cardgame, followup, fieldmap_pilot and pupil on PYTHONPATH.
Use --check-inputs before running with a fresh private destination. Only reviewed
aggregate files in export may leave the compute host.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import SimpleITK as sitk

from cohorts import frame
from feat_lsa import image
from feedback import check
from film_motion import checked
from glm_card import centered, zscore
from group_searchlight import SPACE, template
from guess_film import patterns
from manuscript_stats import tsv
from pilot import one
from prepare import digest, js
from regional_slopes import controls
from slab_tfce import enhancer, inference, peaks
from study import A, ICT
from visual_control import trial_rows

NAMES = (
    "points",
    "letters",
    "points_minus_letters",
    "point_slope",
    "expectedness",
    "gain_minus_loss",
)
FWHM = 5.0
KEYS = list(product((A, ICT), (1, 2)))
CARD = [("card", j) for j in (1, 2)]


def main_weights(d, task):
    """Mean of trial estimates and adjusted slope per within-run predictor SD."""
    v = zscore(np.asarray(d.points if task == A else -d.surprise_bits, float))
    c = controls(d, task)
    z = v - c @ (c.T @ v)
    check(z @ z > 1e-8, "Unidentified trial-level slope")
    return np.stack([np.full(len(d), 1.0 / len(d)), z / (z @ z)])


def money_weights(d):
    check(set(d.outcome) == {1, 2, 3}, "Missing outcome")
    pos = d.trial.to_numpy() / 45
    x = np.column_stack(
        [
            np.eye(3)[d.outcome.to_numpy(int) - 1],
            centered(np.column_stack([pos, pos**2])),
        ]
    )
    check(np.linalg.matrix_rank(x) == 5, "Unidentified monetary contrast")
    op = np.linalg.pinv(x)
    return (op[2] - op[0])[None, :]


def combine(by_run):
    if "card" in by_run:
        return np.mean(by_run["card"], axis=0)
    (a, p), (b, q) = [np.mean(by_run[task], axis=0) for task in (A, ICT)]
    return np.stack([a, b, a - b, p, q])


def align(effects, support, source, ref, transform):
    """Normalize interpolated maps by their nonmissing interpolation weights."""

    def warp(v, interpolation=sitk.sitkLinear):
        obj = sitk.GetImageFromArray(v.T.copy())
        obj.CopyInformation(source)
        moved = sitk.Resample(obj, ref, transform, interpolation, 0, sitk.sitkFloat64)
        return sitk.GetArrayFromImage(moved).T

    use = warp(support.astype(float), sitk.sitkNearestNeighbor) > 0.5
    use &= sitk.GetArrayFromImage(ref).T > 0.5
    den = warp(support.astype(float))[use]
    check(use.any() and np.all(den > 0), "Inconsistent interpolation support")
    result = np.full((len(effects), *use.shape), np.nan, dtype=float)
    block = np.zeros(support.shape)
    for v, dest in zip(effects, result, strict=True):
        block[support] = v
        dest[use] = warp(block)[use] / den
    check(np.isfinite(result[:, use]).all(), "Invalid resampled effect")
    return result


def smooth(values, common):
    """Normalized convolution per person within complete coverage at 2 mm."""
    sigma = FWHM / (2 * np.sqrt(8 * np.log(2)))
    den = gaussian_filter(common.astype(float), sigma, mode="constant")[common]
    check(den.size > 0 and np.all(den > 0), "Empty coverage")
    result = []
    for v in values:
        num = gaussian_filter(np.where(common, v, 0.0), sigma, mode="constant")
        result.append(num[common] / den)
    return np.array(result)


def main_paths(cache, sub):
    # The externally stored pass2 manifest distinguishes base and extension runs.
    files = js(cache / "sources.json")
    paths = [Path(f) for f in files]
    anat = {
        f.parents[1] / "anat"
        for f in paths
        if f.name.endswith("_desc-confounds_timeseries.tsv")
    }
    check(len(anat) == 1, "Ambiguous anatomical source")
    runs = {}
    for key in KEYS:
        task, j = key
        entries = [
            f
            for f in paths
            if f.name == "checked.json"
            and f.parent.name == f"{task}_{j}.feat"
            and f.parent.parent.name == sub
        ]
        hits = [f.parent for f in entries if js(f).get("realignment_terms", 6) == 24]
        check(len(hits) == 1, "Ambiguous FILM source")
        run = hits[0]
        for name in ("checked.json", "trials.tsv", "design.mat"):
            check(digest(run / name) == files[str(run / name)], "Changed FILM metadata")
        runs[key] = run
    return runs, anat.pop()


def inputs(args, sub, paired):
    cache = args.cache / "cache" / sub
    runs, anat = main_paths(cache, sub)
    if paired:
        runs.update(
            {key: args.guess / "film24" / sub / f"card_{key[1]}.feat" for key in CARD}
        )
    metadata = {}
    versions = set()
    for (task, j), run in runs.items():
        mark = checked(run, (sub, task, j))
        versions.add(mark["fsl"])
        check(mark["realignment_terms"] == 24, "Unexpected motion terms")
        if task == "card":
            expected = tsv(args.guess / "labels" / f"{sub}_{j}.tsv").dropna(
                subset=["outcome"]
            )
            d = tsv(run / "trials.tsv")
            np.testing.assert_array_equal(d.pe, 1 + np.arange(len(d)))
            for k in ("trial", "run", "scan", "onset", "outcome", "ishigh", "RT"):
                np.testing.assert_allclose(d[k], expected[k])
            check(
                (args.card / "people" / sub / f"card_{j}.npz").is_file(),
                "Missing paired cache",
            )
        else:
            d = frame(cache, task, j)
            trial_rows(run / "trials.tsv", d)
        check(
            mark["scan"] == d.scan.unique().item() and mark["trials"] == len(d),
            "Run mismatch",
        )
        check(
            all(
                (run / "stats" / f"pe{i}.nii.gz").is_file()
                for i in range(1, 1 + len(d))
            ),
            "Missing trial estimates",
        )
        metadata[task, j] = d
    check(len(versions) == 1, "Inconsistent FILM versions")
    transform = one(anat, f"*from-T1w_to-{SPACE}*.h5")
    anatomical = anat / f"{sub}_desc-brain_mask.nii.gz"
    check(anatomical.is_file(), "Missing anatomical mask")
    return runs, metadata, transform, anatomical


def native(args, sub, runs, metadata, grid, keys):
    cache = args.cache / "cache" / sub
    valid = np.ones(grid.shape, dtype=bool)
    for k in keys:
        for name in ("mask", "mean_func", "stats/sigmasquareds"):
            x = image(runs[k] / (name + ".nii.gz"), grid)
            valid &= np.isfinite(x) & (x > 0)
    # Verify the physical indexing, scale and trial order against prior caches.
    xyz = np.load(cache / "regions.npz")["xyz"]
    ijk = np.rint(xyz / grid.header.get_zooms()[:3]).astype(int)
    row = np.full(valid.shape, -1, dtype=np.int32)
    row[valid] = np.arange(valid.sum())
    index = row[tuple(ijk.T)]
    by_run = {}
    where = np.where(valid)
    for task, j in keys:
        d = metadata[task, j]
        x = patterns(runs[task, j], where, grid, range(1, len(d) + 1))
        check(np.isfinite(x).all(), "Nonfinite trial coefficients")
        if task == "card":
            with np.load(args.card / "people" / sub / f"card_{j}.npz") as z:
                idx = index[z["shared"]]
                ref = z["maps"]
            weights = money_weights(d)
        else:
            idx = index
            ref = np.load(cache / f"{task}_{j}_24.npy", mmap_mode="r")
            weights = main_weights(d, task)
        check((idx >= 0).all(), "Previously validated support missing")
        np.testing.assert_allclose(x[:, idx], ref, atol=2e-5, rtol=1e-6)
        by_run.setdefault(task, []).append(weights @ x)
        del x
    return combine(by_run), valid


def stage(job):
    args, sub, paired, index = job
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    runs, d, transform, anatomical = inputs(args, sub, paired)
    if args.check_inputs:
        return
    ref = sitk.ReadImage(str(template(args.template)))
    brain = sitk.GetArrayFromImage(ref) > 0.5
    xfm = sitk.ReadTransform(str(transform))
    moved = sitk.Resample(
        sitk.ReadImage(str(anatomical)),
        ref,
        xfm,
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    mask = sitk.GetArrayFromImage(moved) > 0
    dice = 2 * (mask & brain).sum() / (mask.sum() + brain.sum())
    check(dice > 0.90, "Anatomical alignment failed")
    path = runs[A, 1] / "mask.nii.gz"
    grid, source = nib.load(path), sitk.ReadImage(str(path))
    for family, keys in [("main", KEYS), ("money", CARD)]:
        if family == "money" and not paired:
            continue
        effect, valid = native(args, sub, runs, d, grid, keys)
        result = align(effect, valid, source, ref, xfm)
        np.save(
            args.output / "aligned" / f"{family}_{index}.npy",
            result,
            allow_pickle=False,
        )
    return float(dice)


def group(args, ref, family, indices, names):
    arrays = [
        np.load(args.output / "aligned" / f"{family}_{i}.npy", mmap_mode="r")
        for i in indices
    ]
    common = np.logical_and.reduce([np.isfinite(a[0]) for a in arrays])
    check(common.any(), "No common mask")
    print(family, len(indices), "people", int(common.sum()), "voxels", flush=True)
    rows = []
    for j, name in enumerate(names):
        x = smooth([a[j] for a in arrays], common)
        effect = x.mean(0)
        t, tfce, p, null = inference(x, common, args.workers)
        np.save(args.output / f"{name}_maxima.npy", null, allow_pickle=False)
        for kind, values in [("mean", effect), ("t", t), ("tfce", tfce), ("p_fwe", p)]:
            data = np.full(common.shape, np.nan, dtype=float)
            data[common] = values
            nib.save(
                nib.Nifti1Image(data, ref.affine), args.output / f"{name}_{kind}.nii.gz"
            )
        peak_rows = peaks(common, ref.affine, t, tfce, p, effect)
        summary = dict(
            contrast=name,
            n=len(indices),
            mask_voxels=common.sum(),
            min_p_fwe=p.min(),
            positive_voxels=((p <= 0.05) & (t > 0)).sum(),
            negative_voxels=((p <= 0.05) & (t < 0)).sum(),
            components=len(peak_rows),
        )
        check(
            summary["positive_voxels"] + summary["negative_voxels"]
            == sum(item["voxels"] for item in peak_rows),
            "Incomplete component table",
        )
        rows.extend(
            [{**summary, **peak} for peak in peak_rows or [dict(sign="none", voxels=0)]]
        )
        print(name, "finished", flush=True)
    return rows


def run(args):
    os.umask(0o077)
    check(1 <= args.workers <= 12, "Worker limit")
    main = js(args.cache / "groups.json")["screen19"]
    paired = js(args.card / "eligible.json")
    check(
        len(main) == len(set(main)) == 19
        and len(paired) == len(set(paired)) == 17
        and set(paired) < set(main),
        "Incorrect cohorts",
    )
    ref = nib.load(template(args.template))
    check(
        ref.shape == (97, 115, 97)
        and nib.aff2axcodes(ref.affine) == ("R", "A", "S")
        and np.allclose(ref.header.get_zooms(), [2, 2, 2]),
        "Wrong template",
    )
    image(args.template / f"tpl-{SPACE}_res-02_T1w.nii.gz", ref)
    enhancer(np.ones((1, 1, 1), bool))
    if not args.check_inputs:
        args.output.mkdir(mode=0o700)
        (args.output / "aligned").mkdir()
    jobs = [(args, s, s in paired, i) for i, s in enumerate(main)]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        dice = list(pool.map(stage, jobs))
    if args.check_inputs:
        print("Input checks completed")
        return
    print("Minimum anatomical Dice", min(dice), flush=True)
    rows = group(args, ref, "main", range(19), NAMES[:5])
    rows += group(
        args, ref, "money", [i for i, s in enumerate(main) if s in paired], NAMES[5:]
    )
    export = args.output / "export"
    export.mkdir()
    fields = [
        "contrast",
        "n",
        "mask_voxels",
        "min_p_fwe",
        "positive_voxels",
        "negative_voxels",
        "components",
        "sign",
        "voxels",
        "x",
        "y",
        "z",
        "mean",
        "t",
        "tfce",
        "p_fwe",
    ]
    pd.DataFrame(rows).reindex(columns=fields).to_csv(
        export / "slab_peaks.csv", index=False, mode="x"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "card", "guess", "template", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check-inputs", action="store_true")
    run(parser.parse_args())
