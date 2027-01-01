"""Exploratory feedback products before and after runwise signal adjustment.

Use the original read-only pass2 root W and its import environment
(including pass2 itself). Supply a new private aggregate TSV as the argument.
Set BLAS to one thread when using multiple workers.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from feedback import check
from film_motion import checked
from manuscript_stats import holm, interval, tsv
from prepare import digest, js
from reward import kernel, noise
from transfer import ICT, KEYS, REGS, ROIS, A, centered

WEIGHTS = ("shrink", "diag", "raw")
PRODUCTS = ("ACT", "ICT", "shared")
MAPS = ("original", "adjusted")
COLUMNS = ["roi", "weights", "product", "maps"]


def remove_signal(pattern, mean, tsnr):
    """Spatial least squares in just one region of one run."""
    check(pattern.shape == mean.shape == tsnr.shape and pattern.ndim == 1, "Map shape")
    check(np.isfinite(pattern).all(), "Invalid pattern")
    check(np.isfinite(mean).all() and (mean > 0).all(), "Invalid run mean")
    check(np.isfinite(tsnr).all() and (tsnr > 0).all(), "Invalid tSNR")
    x = np.column_stack([mean, 1.0 / mean, tsnr])
    x -= x.mean(0)
    scale = x.std(0)
    x /= np.where(scale > 0, scale, 1)
    design = np.column_stack([np.ones(len(x)), x])
    beta, _, rank, _ = np.linalg.lstsq(design, pattern, rcond=None)
    check(len(x) > rank, "No residual spatial degrees of freedom")
    return centered(pattern - design @ beta)


def products(maps, residuals):
    """The task-mean block of reward.measure, in the same run and task order."""
    early, late = [np.stack([maps[A, i], maps[ICT, i]]) for i in (1, 2)]
    for mode in WEIGHTS:
        g = kernel(early, late, residuals, mode)
        values = g[0, 0], g[1, 1], (g[0, 1] + g[1, 0]) / 2
        check(np.isfinite(values).all(), "Nonfinite product")
        for product, value in zip(PRODUCTS, values, strict=True):
            yield mode, product, value


def run_maps(folder, base, sub, xyz, key):
    task, i = key
    name = f"{task}_{i}"
    root = base / sub / (name + ".feat")
    meta = checked(root, (sub, task, i))
    check(meta["realignment_terms"] == 24, "Motion terms")
    trials = np.load(folder / (name + "_24.npy"))
    check(trials.shape == (meta["trials"], len(xyz)), "Trial maps")
    image = nib.load(root / "mean_func.nii.gz")
    index = np.rint(xyz / image.header.get_zooms()[:3]).astype(int)
    check(((index >= 0) & (index < image.shape)).all(), "Mean outside grid")
    mean = image.get_fdata()[tuple(index.T)]
    with np.load(folder / (name + "_fit.npz")) as fit:
        y = fit["y"]
    check(y.shape == (326, len(mean)), "Unexpected run series")
    # prepare.stage cached 100*(Y - temporal mean)/mean_func, before FILM.
    sd = y.std(0, dtype=np.float64)
    check(np.isfinite(sd).all() and (sd > 0).all(), "Invalid temporal SD")
    return trials.mean(0).astype(float), mean, 100.0 / sd


def inputs(w, index, sub):
    """Check frozen inputs without computing any statistical results."""
    folder = w / "cache" / sub
    sources = js(folder / "sources.json")
    bases = {
        f.parents[2]
        for f in map(Path, sources)
        if f.name == "checked.json"
        and f.parents[1].name == sub
        and f.parents[2].name == "film24"
    }
    check(len(bases) == 1, "Ambiguous FILM source")
    base = bases.pop()
    for task, i in KEYS:
        name = f"{task}_{i}"
        root = base / sub / (name + ".feat")
        marker = root / "checked.json"
        check(digest(marker) == sources[str(marker)], "Changed fit metadata")
        for path in [
            root / "mean_func.nii.gz",
            root / "stats/dof",
            root / "stats/pe1.nii.gz",
            root / "stats/res4d.nii.gz",
            folder / (name + "_24.npy"),
            folder / (name + "_fit.npz"),
        ]:
            check(path.is_file(), "Missing run input")
    check((folder / "regions.npz").is_file(), "Missing mask")
    for ext in ("tsv", "hash"):
        check((w / "reward" / f"{index}.{ext}").is_file(), "Missing reference")
    return w, base, index, sub


def person(job):
    w, base, index, sub = job
    folder = w / "cache" / sub
    prior = w / "reward" / str(index)
    saved = tsv(prior.with_suffix(".tsv"))
    saved = saved[saved.terms == 24].set_index("roi", verify_integrity=True)
    check(set(saved.index) == set(REGS) and saved.subject.eq(sub).all(), "Roster")
    rows = []
    with np.load(folder / "regions.npz") as grid:
        residuals, hashes = noise(folder, base, sub, grid)
        check(
            hashes == prior.with_suffix(".hash").read_text().splitlines(), "Residuals"
        )
        runs = {k: run_maps(folder, base, sub, grid["xyz"], k) for k in KEYS}
        by_run = dict(zip(KEYS, residuals, strict=True))
        for roi in REGS:
            mask = grid[roi]
            check(mask.dtype == bool and mask.shape == (len(grid["xyz"]),), "Support")
            r = [
                np.vstack([by_run[A, i][:, mask], by_run[ICT, i][:, mask]])
                for i in (1, 2)
            ]
            original = {k: centered(data[0][mask]) for k, data in runs.items()}
            adjusted = {
                k: remove_signal(original[k], mean[mask], tsnr[mask])
                for k, (_, mean, tsnr) in runs.items()
            }
            for label, maps in zip(MAPS, [original, adjusted], strict=True):
                for mode, product, value in products(maps, r):
                    if label == "original":
                        ref = saved.loc[roi, f"{mode}_centered_{product}"]
                        np.testing.assert_allclose(value, ref, rtol=1e-7, atol=1e-9)
                    rows.append((roi, mode, product, label, value))
    return pd.DataFrame(rows, columns=[*COLUMNS, "value"]).set_index(COLUMNS).value


def aggregate(records):
    expected = pd.MultiIndex.from_product(
        [REGS, WEIGHTS, PRODUCTS, MAPS], names=COLUMNS
    )
    check(len(records) == 19, "Wrong cohort size")
    check(
        all(
            p.index.is_unique and p.index.sort_values().equals(expected.sort_values())
            for p in records
        ),
        "Incomplete product grid",
    )
    data = pd.concat(records, axis=1).loc[expected]
    rows = []
    for keys, values in data.iterrows():
        stats = interval(values.to_numpy())
        rows.append(dict(zip(COLUMNS, keys, strict=True), **stats))
    result = pd.DataFrame(rows).drop(columns=["above", "reference"])
    check(np.isfinite(result[["mean", "low", "high", "t", "p"]]).all().all(), "Summary")
    main = result[result.roi.isin(ROIS)]
    for _, block in main.groupby(["weights", "product", "maps"]):
        check(len(block) == 4, "Incorrect adjustment family")
        result.loc[block.index, "holm4"] = holm(block.p.to_numpy())
    result["unit"] = np.where(
        result.weights == "raw",
        "squared coefficient",
        "noise-normalized product per voxel",
    )
    return result


def verify(summary, reference):
    ref = reference.query("group == 'screen19' and model == 24")
    ref = ref.set_index(["roi", "metric"], verify_integrity=True)
    columns = ["n", "mean", "low", "high", "t", "p", "holm4"]
    for row in summary[summary.maps == "original"].itertuples():
        metric = f"{row.weights}_centered_{row.product}"
        np.testing.assert_allclose(
            [getattr(row, col) for col in columns],
            ref.loc[(row.roi, metric), columns].to_numpy(dtype=float),
            rtol=1e-7,
            atol=1e-9,
            equal_nan=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    out = args.output.resolve()
    w = Path(os.environ["W"]).resolve()
    check(out.parent.is_dir() and not out.exists(), "Need a fresh destination")
    check(
        not any((d / ".git").exists() for d in out.parents),
        "Output inside Git checkout",
    )
    check(not out.is_relative_to(w), "Keep outputs separate")
    groups = js(w / "groups.json")
    roster = groups["screen19"]
    check(len(set(roster)) == len(roster) == 19, "Screened roster")
    check(len(set(groups["all21"])) == len(groups["all21"]) == 21, "Full roster")
    jobs = [inputs(w, groups["all21"].index(s), s) for s in roster]
    for _, base, _, _ in jobs:
        check(not out.is_relative_to(base.parent.resolve()), "Output inside fit source")
    check((w / "export/reward.tsv").is_file(), "Missing aggregate reference")
    if args.check_inputs:
        print("All required files located for", len(jobs), "participants.")
        return
    reference = tsv(w / "export/reward.tsv")
    with ProcessPoolExecutor(args.workers) as pool:
        records = []
        for record in pool.map(person, jobs):
            records.append(record)
            print("Checked", len(records), "of", len(jobs), flush=True)
    results = aggregate(records)
    verify(results, reference)
    results.to_csv(out, mode="x", sep="\t", index=False)
    print(
        "Verified original participant and group products. Wrote", len(results), "rows."
    )


if __name__ == "__main__":
    main()
