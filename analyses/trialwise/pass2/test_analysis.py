"""Small deterministic regressions; no project inputs."""

import numpy as np
import pandas as pd
import pytest

from consistency import weight
from frequency import design
from geometry import evaluate, pattern, inject, directions, moments
from precision import matched
from recovery import expectation, fixed_gls
from reward import inverse, kernel
from simulate_rsa import phases
from recovery import project
from transfer import A, ICT, folds, robust, summaries, targets_for, contrasts
from searchlight import predict


def test_known_geometry_and_interaction():
    base = pattern("game", 0)
    np.testing.assert_allclose(evaluate(base @ base.T)[:5], [1, 0, 1, 0, 2])
    truth = []
    for r in (0, 1):
        b = pattern("interaction", r)
        truth.append(evaluate(b @ b.T)[3])
    assert truth == [1, -1]
    # Identical run terms, but no consistent signal.
    cov = np.kron(np.eye(4), np.ones((4, 4))) + np.eye(16)
    pooled, g, d, i = evaluate(cov)[:4]
    np.testing.assert_allclose([pooled, g, d, i], [0.5, 0, 0, 0])
    np.testing.assert_array_equal(np.diag(matched(cov, False)), np.diag(cov))


def test_count_reversal_preserves_time():
    c = np.kron(np.eye(4), np.ones((4, 4)))

    def score(s):
        return evaluate(design(1, s, "grouped", 0.5, "matched") + c)[:, 1].mean()

    assert score("expected") > 0.01
    assert score("reverse") == pytest.approx(-score("expected"))
    assert score("both") == pytest.approx(0, abs=1e-12)
    rows = [np.repeat(np.arange(1, 5), [3, 5, 7, 9])] * 4
    for x in weight(rows, np.random.default_rng(3), True):
        np.testing.assert_array_equal((x > 0).sum(1), 3)
        np.testing.assert_allclose(x.sum(1), 1)


def test_fixed_fit_and_phase_gram():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(52, 15))
    y = rng.normal(size=(52, 35))
    w, e, _, f, d = fixed_gls(x, y)
    np.testing.assert_allclose(w @ d, np.eye(16), atol=1e-9)
    np.testing.assert_allclose(
        w @ y, np.linalg.lstsq(f @ d, f @ y, rcond=None)[0], atol=1e-9
    )
    z = phases(rng, 1200, len(x))
    noise = project(w, e, z)
    slow = np.fft.irfft(np.fft.rfft(e, axis=0) * z[0, :, None], axis=0)
    np.testing.assert_allclose(noise[0], w @ slow, atol=1e-12)
    np.testing.assert_array_equal(
        noise.reshape(1200, 4, -1).reshape(1200, 16, 35), noise
    )
    gram, cross = moments(noise, directions(rng, 35))
    np.testing.assert_allclose(gram.mean(0), expectation(w, e), atol=0.0013)
    vals = list(inject(gram, cross, 0))
    peak = next(v for kind, k, truth, v in vals if kind == "game" and k == 2)
    assert peak[:, 2].mean() > 0.95


def test_train_only_scaling():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1, 12, 8))
    y = rng.normal(size=(12, 2))
    test = rng.normal(size=(1, 13, 8))
    ref = predict(x, test, y, np.array([8]))
    test[:, 5:] *= 100
    np.testing.assert_allclose(predict(x, test, y, np.array([8]))[:, :5], ref[:, :5])


def test_transfer_reversal_and_folds():
    rng = np.random.default_rng(177)
    data = {}
    labs = {}
    for i in [1, 2]:
        for task in (A, ICT):
            n = 30 + i
            p = np.eye(n) - np.ones((n, n)) / n
            z = p @ rng.normal(size=n)
            y = z[:, None] if task == A else np.column_stack([z, -z])
            labs[task, i] = (
                y / np.linalg.norm(y, axis=0),
                np.tile(p, (y.shape[1], 1, 1)),
            )
            data[task, i] = np.stack([z, -z], axis=1)[None]
    pred = folds(data, labs)
    assert pred.shape == (1, 8, 2)
    np.testing.assert_allclose(summaries(pred)[0], np.tile([1.0, -1.0], (3, 1)))
    for i in (1, 2):
        y, p = labs[ICT, i]
        labs[ICT, i] = y[:, ::-1], p
    np.testing.assert_allclose(folds(data, labs), -pred)
    np.testing.assert_allclose(folds(data, labs, within=True)[0], 1.0)


def test_residual_variation_and_join():
    rng = np.random.default_rng(872)
    rows = pd.DataFrame(
        dict(
            trial=np.arange(40),
            exposure=rng.integers(0, 12, 40),
            deck=rng.integers(1, 4, 40),
            outcome=rng.choice(list("DKXZ"), 40),
            fd=rng.random(40),
            rt=rng.random(40),
            shift_pp=rng.random(40),
            p_prior=rng.uniform(0.1, 0.9, 40),
        )
    )
    rows["surprise_bits"] = -np.log2(rows.p_prior)
    (y, p), stats = targets_for(rows, ICT)
    assert stats["U_net_surprise"] <= stats["U_net"]
    np.testing.assert_allclose(y[:, 4] @ y[:, 1], 0, atol=1e-9)
    np.testing.assert_allclose(p[6] @ y[:, 1], 0, atol=1e-9)
    s = pd.Series([3.0, 8.0, 2.0], index=["c", "b", "a"])
    z = contrasts(
        pd.DataFrame(
            dict(ventral=s, dorsal=s, anterior=s.sort_index() - 1, posterior=s)
        )
    )
    np.testing.assert_allclose(z["ventral-anterior"], 1.0)
    assert robust(np.array([1.0, 2.0, 3.0]))["signflip"] == 0.25


def test_crossnobis_woodbury_and_partition_symmetry():
    rng = np.random.default_rng(137)
    x, y = rng.normal(size=(2, 4, 21))
    r, s = rng.normal(size=(2, 12, 21))
    cov = r.T @ r
    ref = 0.5 * (cov + np.diag(np.diag(cov)))
    np.testing.assert_allclose(inverse(x, r), x @ np.linalg.inv(ref), atol=1e-10)
    np.testing.assert_allclose(
        kernel(x, y, [r, s], "shrink"), kernel(y, x, [s, r], "shrink").T
    )
    assert kernel(x, -x, [r, s], "shrink")[0, 0] < 0
