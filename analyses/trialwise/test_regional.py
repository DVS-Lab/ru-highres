"""Synthetic design and independent-run checks for the two manuscript questions."""

import numpy as np
import pandas as pd
import pytest

from archived_design import setting, vest, weights
from regional import (
    PEAK,
    aggregate,
    contrasts,
    design_noise,
    run_model,
    summarize,
    validate_projection,
)


def test_region_specific_pairs(tmp_path):
    dest = tmp_path / "film"
    dest.mkdir()
    pd.DataFrame(
        dict(
            subject=["example"] * 3,
            method=["film"] * 3,
            roi=["posterior", "dorsal", "ventral"],
            independent_difference=[1, 2, 3],
            diagonal_trend_difference=[4, 5, 7],
        )
    ).to_csv(dest / "rsa.tsv", sep="\t", index=False)
    aggregate(tmp_path, [dest])
    table = pd.read_csv(tmp_path / "interactions.tsv", sep="\t")
    assert table.ventral_minus_dorsal.tolist() == [1, 2]
    assert table.anterior_minus_posterior.isna().all()
    assert table.striatum_minus_hippocampus.isna().all()


def test_archived_design_and_noise(tmp_path):
    rng = np.random.default_rng(321)
    path = tmp_path / "design.mat"
    x = rng.normal(size=(326, 6))
    x[:, 4] = x[:, :4].sum(axis=1) + rng.normal(size=326)
    np.savetxt(path, x, header="/NumWaves 6\n/NumPoints 326\n/Matrix", comments="")
    w = weights(vest(path), np.eye(6))
    samples = w @ rng.normal(size=(326, 12000))
    np.testing.assert_allclose(design_noise([w]), np.corrcoef(samples), atol=0.025)
    with pytest.raises(ValueError, match="contrasts"):
        weights(x, np.eye(6)[::-1])
    assert setting('set fmri(custom1) "a b.txt"', "fmri(custom1)") == "a b.txt"


def test_projection_bounds():
    data = np.array([[4.1, 2.2]], dtype=float)
    stored = data.astype(np.float32)
    bound = np.spacing(stored).astype(float) / 2
    validate_projection(np.eye(1), stored, data, bound)
    with pytest.raises(ValueError, match="rounding"):
        validate_projection(np.eye(1), stored, data + 0.0001, bound)


def test_shared_run_noise_is_not_task_separation():
    rng = np.random.default_rng(88)
    data = rng.normal(size=(2, 2, 4, 6000))
    data += rng.normal(size=(2, 2, 1, 6000))
    score = contrasts(*data)
    for name in ("affective", "informative"):
        assert 0.46 < score["pooled_" + name] < 0.54
        assert abs(score["independent_" + name]) < 0.04
        assert abs(score["match_advantage_" + name]) < 0.04
    data[:, 1] = data[:, 0]
    known = contrasts(*data)
    assert known["independent_average"] > 0.45
    assert known["match_advantage_informative"] > 0.4


def test_diagonal_model_is_not_activation():
    rng = np.random.default_rng(19)
    original = rng.normal(size=(4, 5000))
    r = np.arange(1, 5)[:, None] / 5
    other = r * original + np.sqrt(1 - r**2) * rng.normal(size=original.shape)
    pair = np.stack([original, other])
    score = contrasts(pair, pair + 100)
    assert score["diagonal_trend_informative"] > 0.99
    assert np.isclose(score["diagonal_trend_difference"], 0, atol=1e-10)


def test_projection_matches_direct_glm(tmp_path):
    rng = np.random.default_rng(119)
    n = 40
    levels = rng.permutation(np.tile(np.arange(1, 5), 10))
    rows = pd.DataFrame(
        dict(
            trial=np.arange(1, n + 1),
            legacy_level=levels,
            points=levels,
            scan=2,
            outcome=levels.astype(str),
            fd=rng.random(n),
            rt=rng.random(n),
            deck=rng.integers(1, 4, n),
            exposure=rng.integers(0, 20, n),
            surprise_bits=rng.normal(size=n),
        )
    )
    fb = rng.normal(size=(326, n))
    shared = np.column_stack([rng.normal(size=(326, 3)), np.ones(326)])
    full = np.column_stack([fb, shared])
    key = tmp_path / "affective_1"
    pd.DataFrame(
        full, columns=[f"outcome_{i}" for i in rows.trial] + ["decisions", "a", "b", "intercept"]
    ).to_csv(str(key) + "_lsa.tsv", sep="\t", index=False)
    y = rng.normal(size=(326, 6))
    joint = np.column_stack([fb @ (levels[:, None] == np.arange(1, 5)), shared])
    beta = np.linalg.lstsq(joint, y, rcond=None)[0]
    np.save(str(key) + "_residuals.npy", (y - joint @ beta).astype(np.float32))
    np.save(str(key) + "_lsa_betas.npy", np.linalg.lstsq(full, y, rcond=None)[0][:n])
    grid = {r: np.ones(6, bool) for r in ["anterior", "posterior", "dorsal", "ventral"]}
    out, w, _ = run_model(tmp_path, tmp_path, "affective", 1, rows, grid, beta[:4])
    z = (levels - levels.mean()) / levels.std()
    x = np.column_stack([fb @ z, shared, fb.sum(axis=1)])
    direct = np.linalg.lstsq(x, y, rcond=None)[0][0].mean() * PEAK
    np.testing.assert_allclose(out[0]["peak_per_sd"], direct, atol=1e-7)
    np.testing.assert_allclose(np.diag(design_noise([w, w])), 1.0)


def test_equal_participant_weight():
    rows = pd.DataFrame(dict(subject=list("abc"), roi="demo", r=[0.5, 0.2, -0.4]))
    summary = summarize(rows, ["roi"], ["r"])
    assert summary["count"].iloc[0] == 3 and np.isclose(summary["mean"].iloc[0], 0.1)
