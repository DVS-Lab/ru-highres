"""Synthetic tests for run-held-out visual identity analysis."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from visual_control import decode, fold, ready, shuffle_labels, trial_rows


def test_shuffles_and_ridge():
    rng = np.random.default_rng(2)
    train, test = rng.normal(size=(16, 40)), rng.normal(size=(20, 40)) + 0.2
    y = np.tile(np.arange(4), 4)
    z = np.tile(np.arange(4), 5)
    deck = rng.integers(1, 4, len(y))
    perm = shuffle_labels(y, deck, rng, 12)
    assert np.array_equal(perm[0], y)
    assert not np.array_equal(perm[1], y)
    for d in np.unique(deck):
        ix = deck == d
        assert np.all(np.sort(perm[:, ix], axis=1) == np.sort(y[ix]))
    accuracy, guess = fold(train, test, perm, np.tile(z, (13, 1)))
    scale = StandardScaler().fit(train)
    for i in (0, 3):
        model = Ridge(alpha=train.shape[1], fit_intercept=False)
        target = np.eye(4)[perm[i]]
        model.fit(scale.transform(train), target - target.mean(axis=0))
        pred = model.predict(scale.transform(test)).argmax(axis=1)
        if not i:
            np.testing.assert_array_equal(pred, guess)
        assert accuracy[i] == pytest.approx(balanced_accuracy_score(z, pred))


def test_recover_identity_even_with_global_offsets():
    rng = np.random.default_rng(4)
    patterns = rng.normal(size=(4, 120))
    labels = [np.tile(np.arange(4), n) for n in [7, 8]]
    decks = [np.ones(len(y)) for y in labels]
    data = [
        patterns[y] + rng.normal(size=(len(y), 1)) * 100 + rng.normal(size=(len(y), 120)) * 0.1
        for y in labels
    ]
    scores, preds = decode(data, labels, decks, n=99)
    assert scores["balanced"] == 1
    assert scores["centered_r"] > 0.98 and scores["null_mean"] < 0.35
    for a, b in zip(labels, preds, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="Missing identity"):
        decode(data, [labels[0], labels[1] % 3], decks, n=9)


def test_require_both_runs_and_no_holds(tmp_path):
    s = "example"
    j = tmp_path / "jobs" / s
    j.mkdir(parents=True)
    status = j / "status.json"
    status.write_text(json.dumps(dict(step="complete", review=[])))
    for r in (1, 2):
        f = tmp_path / "feat-lsa" / s / f"affective_{r}.feat"
        f.mkdir(parents=True)
        (f / "checked.json").write_text("{}")
        assert ready(tmp_path, s, "affective") == (r == 2)
    status.write_text(json.dumps(dict(step="complete", review=["anterior"])))
    assert not ready(tmp_path, s, "affective")
    e = pd.DataFrame(dict(trial=[2, 4], beta_row=[0, 1], onset=[21, 60], run=1, scan=2))
    path = tmp_path / "trials.tsv"
    e.assign(pe=[1, 2]).to_csv(path, sep="\t", index=False)
    assert trial_rows(path, e).pe.tolist() == [1, 2]
    with pytest.raises(ValueError, match="Trial mismatch"):
        trial_rows(path, e.iloc[::-1])
