"""Synthetic checks of response scale, held-out distances, and watcher gates."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist

import visual_checks as vc


def test_activation():
    assert vc.PEAK == pytest.approx(0.208783, abs=1e-6)
    data = [np.array([[0, 2], [2, 4]]), np.array([[-2, 0]])]
    score = vc.activation(data)
    assert score["peak_1"] == pytest.approx(2 * vc.PEAK)
    assert score["peak_mean"] == pytest.approx(0.5 * vc.PEAK)
    assert not score["both_positive"]
    assert score["map_r"] == pytest.approx(1)


def test_geometry():
    x = np.random.default_rng(7).normal(size=(4, 20))
    x -= x.mean(axis=1, keepdims=True)
    pixels = pdist(x)
    for sign in (-1, 1):
        levels = np.stack([x, sign * x + np.arange(4)[:, None] + 100])
        d, result = vc.geometry(levels, pixels)
        np.testing.assert_allclose(d, sign * pixels**2 / 20)
        assert result["pixel_rho"] == pytest.approx(sign)
        assert result["label_tail"] == (1 / 24 if sign == 1 else 1)
    _, flat = vc.geometry(np.zeros_like(levels), pixels)
    assert np.isnan(flat["pixel_rho"]) and np.isnan(flat["label_tail"])


def test_follow(tmp_path, monkeypatch):
    root = tmp_path / "visual-checks"
    root.mkdir()
    model = {k: dict(alphabet=v, rms=list(range(1, 7))) for k, v in vc.TASKS.items()}
    file = root / "pixels.json"
    file.write_text(json.dumps(dict(tasks=model)))
    (tmp_path / "participants.json").write_text(json.dumps([str(i) for i in range(19)]))
    calls = []

    def write(batch, sub, task, pixels, out):
        calls.append(task)
        pd.DataFrame([dict(subject=sub, task=task)]).to_csv(
            out / "checks.tsv", sep="\t", index=False
        )

    monkeypatch.setattr(vc, "analyze", write)
    monkeypatch.setattr(vc, "ready", lambda *args: True)
    for task in vc.TASKS:
        dest = tmp_path / "visual-control" / "0" / task
        dest.mkdir(parents=True)
        (dest / "scores.tsv").touch()
        assert vc.follow(tmp_path, False) == 0
    assert calls == list(vc.TASKS)
    assert len(pd.read_csv(root / "checks.tsv", sep="\t")) == 2
    model[task]["alphabet"] = model[task]["alphabet"][::-1]
    file.write_text(json.dumps(dict(tasks=model)))
    with pytest.raises(ValueError, match="pixel model"):
        vc.follow(tmp_path, False)
