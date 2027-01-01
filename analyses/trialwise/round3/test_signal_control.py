"""Synthetic checks for the independent-run products and signal regressors."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

here = Path(__file__).resolve().parent
sys.path[:0] = [
    str(p)
    for p in (
        here,
        here.parent / "pass2",
        here.parent,
        here.parents[1] / "fieldmap_pilot",
    )
]

ctrl = import_module("signal_control")
measure = import_module("reward").measure


def test_orthogonal_signal_and_rank_deficiency():
    rng = np.random.default_rng(911)
    mean = rng.uniform(70, 130, 105)
    tsnr = rng.uniform(20, 50, 105)
    x = np.column_stack([np.ones(len(mean)), mean, 1 / mean, tsnr])
    y = rng.normal(size=len(mean))
    expected = y - x @ np.linalg.pinv(x) @ y
    contaminated = y + x @ np.array([70, 8, 90, -4])
    actual = ctrl.remove_signal(contaminated, mean, tsnr)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    np.testing.assert_allclose(actual @ x, 0, atol=1e-8)
    np.testing.assert_allclose(
        ctrl.remove_signal(y, mean * 50, tsnr), expected, atol=1e-10
    )
    constant = np.ones(len(mean))
    np.testing.assert_allclose(ctrl.remove_signal(y, constant, constant), y - y.mean())
    with pytest.raises(ValueError, match="Invalid run mean"):
        ctrl.remove_signal(y, -mean, tsnr)
    with pytest.raises(ValueError, match="Invalid tSNR"):
        ctrl.remove_signal(y, mean, tsnr * 0)


def test_original_products_match_measure_and_cross_opposite_runs():
    rng = np.random.default_rng(72)
    maps, trials, labels, weights = {}, {}, {}, []
    for j, key in enumerate(ctrl.KEYS):
        n = 13 + j
        names = ["points"] if key[0] == ctrl.A else ["programmed", "shift_pp"]
        y = rng.normal(size=(n, len(names)))
        y -= y.mean(0)
        y /= np.linalg.norm(y, axis=0)
        p = np.eye(n) - np.ones((n, n)) / n
        labels[key] = (y, np.tile(p, (y.shape[1], 1, 1)), names)
        levels = np.eye(4)[np.arange(n) % 4].T
        weights.append(levels / levels.sum(1, keepdims=True))
        trials[key] = rng.normal(size=(n, 25)) + j
        maps[key] = ctrl.centered(trials[key].mean(0))
    residuals = rng.normal(size=(2, 14, 25))
    ref = measure(trials, residuals, labels, weights, [])
    actual = {(m, k): v for m, k, v in ctrl.products(maps, residuals)}
    assert len(actual) == 9
    for (mode, product), value in actual.items():
        assert value == pytest.approx(ref[f"{mode}_centered_{product}"])
    cross = maps[ctrl.A, 1] @ maps[ctrl.ICT, 2] + maps[ctrl.ICT, 1] @ maps[ctrl.A, 2]
    assert actual["raw", "shared"] == pytest.approx(cross / (2 * 25))


def test_tsnr_and_voxel_order(tmp_path):
    rng = np.random.default_rng(77)
    task, i = ctrl.KEYS[0]
    key = f"{task}_{i}"
    sub = "synthetic"
    run = tmp_path / sub / f"{key}.feat"
    run.mkdir(parents=True)
    meta = {
        "subject": sub,
        "task": task,
        "run": i,
        "trials": 29,
        "realignment_terms": 24,
    }
    (run / "checked.json").write_text(json.dumps(meta))
    volume = rng.uniform(20, 75, (6, 6, 4))
    affine = np.diag([1.5, 2, 3, 1])
    nib.save(nib.Nifti1Image(volume, affine), run / "mean_func.nii.gz")
    idx = np.array([[3, 2, 1], [1, 0, 3], [2, 4, 2], [0, 2, 3]])
    xyz = idx * np.diag(affine)[:3]
    mean = volume[tuple(idx.T)]
    y = mean + rng.normal(size=(326, len(mean))) * [2, 5, 3, 6]
    psc = 100 * (y - y.mean(0)) / mean
    trials = rng.normal(size=(29, len(mean)))
    np.save(tmp_path / (key + "_24.npy"), trials)
    np.savez(tmp_path / (key + "_fit.npz"), y=psc)
    args = tmp_path, tmp_path, sub, xyz, (task, i)
    pattern, mu, tsnr = ctrl.run_maps(*args)
    np.testing.assert_allclose(mu, mean)
    np.testing.assert_allclose(pattern, trials.mean(0))
    np.testing.assert_allclose(tsnr, mean / y.std(0))
    np.savez(tmp_path / (key + "_fit.npz"), y=psc * 0)
    with pytest.raises(ValueError, match="Invalid temporal SD"):
        ctrl.run_maps(*args)


def test_grid_t_intervals_and_holm_per_product():
    index = pd.MultiIndex.from_product(
        [ctrl.REGS, ctrl.WEIGHTS, ctrl.PRODUCTS, ctrl.MAPS], names=ctrl.COLUMNS
    )
    rng = np.random.default_rng(299)
    x = rng.normal(0.35, 1, (19, len(index)))
    records = [pd.Series(row, index=index) for row in x]
    records[2] = records[2].iloc[::-1]
    result = ctrl.aggregate(records)
    assert len(result) == 90 and result.n.eq(19).all()
    assert result.holm4.isna().equals(result.roi.eq("V1V2"))
    assert not {"subject", "above"} & set(result)
    np.testing.assert_allclose(result["mean"], x.mean(0))
    np.testing.assert_allclose(
        result.high, x.mean(0) + t.ppf(0.975, 18) * x.std(0, ddof=1) / np.sqrt(19)
    )
    for _, frame in result[result.roi.isin(ctrl.ROIS)].groupby(
        ["weights", "product", "maps"]
    ):
        ordered = frame.sort_values("p")
        expected = (ordered.p * [4, 3, 2, 1]).cummax().clip(upper=1)
        np.testing.assert_allclose(ordered.holm4, expected)
    old = result.query("maps == 'original'").copy()
    old["group"], old["model"] = "screen19", 24
    old["metric"] = old.weights + "_centered_" + old["product"]
    ctrl.verify(result, old)
    old.loc[old.index[1], "t"] += 1
    with pytest.raises(AssertionError):
        ctrl.verify(result, old)
    with pytest.raises(ValueError, match="Incomplete product grid"):
        ctrl.aggregate([records[0].iloc[1:], *records[1:]])


def test_frozen_participant_roundtrip(tmp_path):
    """Use small independent regional masks and known FILM noise on a mock grid."""
    sub = "synthetic"
    cache = tmp_path / "cache" / sub
    cache.mkdir(parents=True)
    prior = tmp_path / "reward"
    prior.mkdir()
    shape = (5, 3, 3)
    xyz = np.argwhere(np.ones(shape))
    masks = {r: xyz[:, 0] == j for j, r in enumerate(ctrl.REGS)}
    np.savez(cache / "regions.npz", xyz=xyz, **masks)
    rng = np.random.default_rng(812)
    original, adjusted, hashes = {}, {}, []
    sources = {}
    for key in ctrl.KEYS:
        task, i = key
        name = f"{task}_{i}"
        root = tmp_path / "film24" / sub / (name + ".feat")
        stats = root / "stats"
        stats.mkdir(parents=True)
        meta = {
            "subject": sub,
            "task": task,
            "run": i,
            "trials": 18,
            "realignment_terms": 24,
        }
        (root / "checked.json").write_text(json.dumps(meta))
        marker = root / "checked.json"
        sources[str(marker)] = hashlib.sha256(marker.read_bytes()).hexdigest()
        # Orthogonal centered noise columns so each half's covariance is identity.
        mean = rng.integers(70, 120, size=len(xyz)).astype(float)
        e = np.eye(len(xyz)) * mean / 100
        noise = np.column_stack([e, -e]).reshape((*shape, -1))
        (stats / "dof").write_text("2")
        trials = rng.normal(size=(18, len(xyz)))
        for file, values in (
            (root / "mean_func.nii.gz", mean.reshape(shape)),
            (stats / "pe1.nii.gz", (trials[0] * mean / 100).reshape(shape)),
            (stats / "res4d.nii.gz", noise),
        ):
            nib.save(nib.Nifti1Image(values, np.eye(4)), file)
        hashes.append(hashlib.sha256((stats / "res4d.nii.gz").read_bytes()).hexdigest())
        np.save(cache / (name + "_24.npy"), trials)
        y = rng.normal(size=(326, len(mean)))
        np.savez(cache / (name + "_fit.npz"), y=y)
        for roi, mask in masks.items():
            pattern = trials[:, mask].mean(0)
            original[roi, key] = pattern - pattern.mean()
            x = np.column_stack(
                [
                    np.ones(mask.sum()),
                    mean[mask],
                    1 / mean[mask],
                    100 / y[:, mask].std(0),
                ]
            )
            adjusted[roi, key] = pattern - x @ np.linalg.pinv(x) @ pattern
    (prior / "0.hash").write_text("\n".join(hashes))
    rows = []
    for roi in ctrl.REGS:
        row = {"subject": sub, "terms": 24, "roi": roi}
        for mode, product, value in ctrl.products(
            {k: original[roi, k] for k in ctrl.KEYS}, [np.eye(9)] * 2
        ):
            row[f"{mode}_centered_{product}"] = value
        rows.append(row)
    pd.DataFrame(rows).to_csv(prior / "0.tsv", index=False, sep="\t")
    (cache / "sources.json").write_text(json.dumps(sources))
    values = ctrl.person(ctrl.inputs(tmp_path, 0, sub))
    assert len(values) == 90
    for roi in ctrl.REGS:
        entry = values.loc[(roi, "raw", "shared", "adjusted")]
        expected = (
            adjusted[roi, (ctrl.A, 1)] @ adjusted[roi, (ctrl.ICT, 2)]
            + adjusted[roi, (ctrl.A, 2)] @ adjusted[roi, (ctrl.ICT, 1)]
        ) / 18
        assert entry == pytest.approx(expected)
