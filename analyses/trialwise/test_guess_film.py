"""Synthetic guessing run, design, support and handoff tests."""

import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import guess_film as film
import guess_queue
from pilot import MOTION
from test_guessing_transfer import log


def run_log():
    raw, feedback = log()
    choices = pd.DataFrame(
        dict(
            trial_type="choice",
            onset=raw.decisionphase_onset,
            duration=raw.RT + 0.5,
            response_time=raw.RT + 0.5,
        )
    )
    fb = feedback.rename(columns={"label": "trial_type"}).assign(duration=0.75)
    fb.loc[1, ["trial_type", "duration"]] = ["missed_trial", 2.0]
    bids = (
        pd.concat([choices.drop(index=1), fb])
        .sort_values("onset")
        .reset_index(drop=True)
    )
    return raw, bids


def test_guess_design(tmp_path):
    raw, bids = run_log()
    event = film.events(raw, bids, 1)
    assert not event.decode.iloc[1:3].any()
    assert event.choice_duration.iloc[0] == raw.RT.iloc[0] + 0.5
    times = 2 * np.arange(272) + 0.97
    conf = np.random.default_rng(13).normal(size=(272, 6))
    frame, hits = film.frame_for(event, times, conf, MOTION)
    assert len(hits) == 44 and "outcome_2" not in frame and "outcome_3" in frame
    assert "misses" in frame and "decisions" in frame
    with pytest.raises(ValueError, match="Invalid design"):
        film.design(frame, hits, tmp_path)
    x = film.design(frame, hits, tmp_path, volumes=272)
    assert x.shape == (272, 44 + 24 + 2)
    assert "set fmri(npts) 272" in (tmp_path / "design.fsf").read_text()
    bids.loc[0, "duration"] -= 0.5
    with pytest.raises(AssertionError):
        film.events(raw, bids, 1)


def test_six_run_decoding(tmp_path, monkeypatch):
    rng = np.random.default_rng(391)
    s = "sub-fake"
    shape = (4, 4, 2)
    ref = nib.Nifti1Image(np.ones(shape, dtype="u1"), np.eye(4))
    rois = {k: np.ones(shape, bool) for k in film.SOURCES}
    monkeypatch.setattr(
        film, "main_rois", lambda p, s: (p, p, ref, rois, dict.fromkeys(rois, 1.0))
    )
    (tmp_path / "labels").mkdir()
    tables = {}
    maps = {}

    def read(path, ref):
        return maps[path]

    monkeypatch.setattr(film, "image", read)
    monkeypatch.setattr(film, "targets", lambda p, s, t: pd.concat(tables[t]))
    for k, task in enumerate(["card", *film.TASKS]):
        tables[task] = []
        for i in (1, 2):
            f = tmp_path / s / f"{task}_{i}.feat"
            f.mkdir(parents=True)
            if task == "card":
                labels = film.events(*run_log(), i)
                film.save_table(tmp_path / "labels" / f"{s}_{i}.tsv", labels)
                rows = labels.dropna(subset=["outcome"])
                y = rows.outcome.to_numpy() - 2
            else:
                rows = pd.DataFrame(
                    dict(
                        trial=np.arange(1, 41),
                        run=i,
                        scan=k + 2 * (i - 1),
                        onset=10 * np.arange(40),
                        beta_row=np.arange(40) + 40 * (i - 1),
                        rt=rng.random(40),
                        fd=rng.random(40),
                        deck=rng.integers(1, 4, 40),
                        exposure=rng.integers(1, 12, 40),
                        outcome=rng.choice(list("DKXZ"), 40),
                        points=rng.normal(size=40),
                        shift_pp=rng.normal(size=40),
                    )
                )
                tables[task].append(rows)
                y = (
                    rows.points.to_numpy()
                    if task == "affective"
                    else -rows.shift_pp.to_numpy()
                )
            film.save_table(
                f / "trials.tsv", rows.assign(pe=np.arange(1, len(rows) + 1))
            )
            rec = dict(
                subject=s,
                task=task,
                run=i,
                scan=int(rows.scan.iloc[0]),
                trials=len(rows),
                realignment_terms=24,
                fsl="test",
            )
            (f / "checked.json").write_text(json.dumps(rec))
            for name in ("mask", "mean_func", "stats/sigmasquareds"):
                maps[f / (name + ".nii.gz")] = np.ones(shape)
            maps[f / "mask.nii.gz"].flat[2 * k + i - 1] = 0
            for j, v in enumerate(y, 1):
                maps[f / "stats" / f"pe{j}.nii.gz"] = v * np.arange(32).reshape(shape)
    out = film.score(tmp_path, tmp_path, s)
    guess_queue.validate(out, [s])
    assert (out.voxels == 26).all()
    np.testing.assert_allclose(out.points_minus_shift, 2, atol=1e-6)
    with pytest.raises(ValueError):
        guess_queue.validate(out.iloc[1:], [s])
    (tmp_path / s / "card_1.feat" / "checked.json").write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="Mismatched run"):
        film.score(tmp_path, tmp_path, s)
