"""Synthetic checks for FEAT design, paired reliability and pilot gating."""

import json

import numpy as np
import pandas as pd
import pytest

import feat_queue as queue
from feat_lsa import design
from pilot import SOURCES
from reliability import metrics


def test_design_preserves_outcome_scale_and_skips_misses(tmp_path):
    rng = np.random.default_rng(14)
    frame = pd.DataFrame(
        rng.normal(size=(326, 6)),
        columns=["outcome_1", "outcome_2", "outcome_4", "outcome_5", "decisions", "motion"],
    )
    frame["intercept"] = 1
    events = pd.DataFrame(dict(trial=[1, 2, 4, 5]))
    x = design(frame, events, tmp_path)
    fitted = np.loadtxt(tmp_path / "design.mat", skiprows=5)
    np.testing.assert_allclose(fitted, x)
    np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(x[:, 4:].std(axis=0), 1)
    np.testing.assert_allclose(np.loadtxt(tmp_path / "design.con", skiprows=10), np.eye(4, 6))
    y = rng.normal(size=(326, 15)) + 500
    beta = np.linalg.lstsq(frame, y, rcond=None)[0]
    np.testing.assert_allclose(np.linalg.lstsq(x, y, rcond=None)[0][:4], beta[:4], atol=1e-10)
    with pytest.raises(ValueError, match="order"):
        design(frame, events.iloc[::-1], tmp_path)
    with pytest.raises(ValueError, match="Rank"):
        design(frame.assign(motion=frame.decisions), events, tmp_path)


def test_compare_paired_levels(tmp_path):
    rng = np.random.default_rng(9)
    src = tmp_path / "first-level/results/example"
    audit = tmp_path / "first-level/reliability/example"
    root = tmp_path / "feat-lsa/example"
    for p in (src, audit, root):
        p.mkdir(parents=True)
    vox = {name: np.arange(48) // 12 == i for i, name in enumerate(SOURCES)}
    np.savez(src / "grid.npz", indices=np.arange(48), **vox)
    events = pd.DataFrame(
        dict(
            run=np.repeat([1, 2], 4),
            scan=np.repeat([2, 4], 4),
            trial=[1, 2, 4, 5] * 2,
            legacy_level=[1, 2, 3, 4] * 2,
            beta_row=np.arange(8),
        )
    )
    events.to_csv(src / "affective_events.tsv", sep="\t", index=False)
    patterns = rng.normal(size=(2, 4, 48))
    for run in (1, 2):
        p = root / f"affective_{run}.feat"
        p.mkdir()
        (p / "checked.json").write_text("{}")
        rows = events[events.run == run].assign(pe=np.arange(1, 5))
        rows.to_csv(p / "trials.tsv", sep="\t", index=False)
        np.save(audit / f"affective_{run}_lsa_betas.npy", patterns[run - 1])
        np.save(p / "roi_psc.npy", patterns[0])
    pd.DataFrame(
        [
            dict(task="affective", model="lsa", roi=k, **metrics(patterns[:, :, v]))
            for k, v in vox.items()
        ]
    ).to_csv(audit / "scores.tsv", sep="\t", index=False)
    queue.compare(tmp_path, "example", ["affective"])
    result = pd.read_csv(root / "paired.tsv", sep="\t")
    np.testing.assert_allclose(result.film_centered_r, 1)
    np.testing.assert_allclose(result.delta_centered_r, 1 - result.ols_centered_r)
    rows.iloc[::-1].to_csv(p / "trials.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="Trial mismatch"):
        queue.compare(tmp_path, "example", ["affective"])


def test_pilot_gate_and_qc(tmp_path, monkeypatch):
    subjects = [f"case{i}" for i in range(19)]
    upstream = {s: ("complete" if i < 3 else "review") for i, s in enumerate(subjects)}
    (tmp_path / "participants.json").write_text(json.dumps(subjects))
    root = tmp_path / "feat-lsa"
    root.mkdir()
    for s in subjects[:3]:
        audit = tmp_path / "first-level/reliability" / s
        audit.mkdir(parents=True)
        (audit / "audit.json").write_text("{}")
    (tmp_path / "first-level/status.json").write_text(json.dumps(upstream))
    called = []

    def work(batch, s, t, r):
        called.append(s)
        path = root / s / f"{t}_{r}.feat"
        path.mkdir(parents=True)
        (path / "checked.json").write_text("{}")
        return 0

    def report(batch, s, tasks):
        (root / s / "paired.tsv").write_text(f"subject\n{s}\n")

    monkeypatch.setattr(queue, "worker", work)
    monkeypatch.setattr(queue, "capacity", lambda _: True)
    monkeypatch.setattr(queue, "compare", report)
    sleep = queue.time.sleep
    monkeypatch.setattr(queue.time, "sleep", lambda _: sleep(0.005))
    assert queue.follow(tmp_path, subjects[:2], 2) == 1
    assert sorted(called[:8]) == sorted(subjects[:2] * 4)
    assert called[8:] == [subjects[2]] * 4
    assert json.loads((root / "status.json").read_text())[subjects[3]] == "review"
    assert queue.follow(tmp_path, subjects[:2], 2) == 1
    assert len(called) == 12
