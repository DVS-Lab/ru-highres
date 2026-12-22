"""Synthetic controls for searchlight regression and the informative labels."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from information_levels import add_frequency
from searchlight import offsets, predict, search, label_set, NAMES


def test_decoding_matches_ridge():
    rng = np.random.default_rng(5)
    train = rng.normal(size=(3, 28, 17))
    test = rng.normal(size=(3, 25, 17))
    y = rng.normal(size=(28, 4))
    predicted = predict(train, test, y, np.full(3, 17))
    for i, block in enumerate(train):
        scale = StandardScaler().fit(block)
        model = Ridge(alpha=17, fit_intercept=False).fit(scale.transform(block), y)
        np.testing.assert_allclose(
            model.predict(scale.transform(test[i])), predicted[i], atol=1e-10
        )


def test_known_local_pattern_and_boundary():
    rng = np.random.default_rng(929)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mask = np.ones((7, 7, 7), bool)
    assert len(offsets(affine)) == 33
    weight = rng.normal(size=(mask.sum(), 1))
    features, labels = [], []
    for n in [37, 39]:
        y = rng.normal(size=(n, 1))
        y -= y.mean(0)
        labels.append((y / np.linalg.norm(y), np.array([np.eye(n) - 1 / n]), {}))
        features.append(weight @ y.T + rng.normal(size=(1, n)))
    scores, sizes = search(features, labels, mask, affine)
    assert sizes[3, 3, 3] == 33 and sizes[0, 0, 0] == 0
    assert np.isnan(scores[0, 0, 0]).all() and np.all(scores[sizes > 0] > 0.9999)


def test_labels():
    rng = np.random.default_rng(617)
    n = 40
    table = pd.DataFrame(
        dict(
            trial=np.arange(1, n + 1),
            exposure=rng.integers(0, 25, n),
            deck=rng.integers(1, 4, n),
            outcome=rng.choice(list("DKXZ"), n),
            shift_pp=rng.random(n),
            fd=rng.random(n),
            rt=rng.random(n),
            surprise_bits=rng.random(n),
        )
    )
    y, p, retained = label_set(table, "informative")
    assert y.shape == (40, 4) and list(retained) == list(NAMES["informative"])
    assert np.allclose(p[-1] @ y[:, -1], y[:, -1])
    assert np.allclose(y[:, -1] @ add_frequency(table).programmed, 0)
    assert np.allclose(y[:, -1] @ table.surprise_bits, 0)
