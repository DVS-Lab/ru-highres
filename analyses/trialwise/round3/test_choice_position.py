"""Synthetic tests for trial alignment, first-level separation and run-held-out decoding."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

here = Path(__file__).resolve().parent
sys.path[:0] = [
    str(p)
    for p in (
        here,
        here.parent / "pass2",
        here.parent,
        here.parents[1] / "fieldmap_pilot",
        here.parents[1] / "pupil",
    )
]

import choice_position as cp  # noqa: E402


def fake_run(folder, subject, game, run, scan):
    rng = np.random.default_rng(scan)
    start = 0.95
    times = start + 2 * np.arange(326)
    clock = 4 + 16 * np.arange(40)
    events = []
    for i, onset in enumerate(clock):
        if i == 11:
            events.append((onset, 2.5, "missed_trial", np.nan))
            continue
        rt = rng.uniform(0.4, 2.45) + 0.75
        deck = 1 + (i + run) % 3
        symbol = cp.TASKS[game][i % 4]
        events += [
            (onset, rt, f"choice_deck_{deck}", rt),
            (onset + 7, 1, f"feedback_{symbol}", np.nan),
        ]
    stem = f"{subject}_task-{game}_run-{run:02}"
    bold = folder / (stem + "_bold.json")
    bold.write_text("{}")
    ev = folder / (stem + "_events.tsv")
    pd.DataFrame(
        events, columns=["onset", "duration", "trial_type", "response_time"]
    ).to_csv(
        ev,
        sep="\t",
        index=False,
    )
    raw = cp.read_run(ev, game, run)
    rows = pd.DataFrame([r for r in raw if r["deck"] is not None])
    rows["scan"] = scan
    key = f"{game}_{run}"
    rows.to_csv(folder / (key + ".tsv"), sep="\t", index=False)
    pooled = cp.responses(times, rows.choice_onset, rows.rt).sum(1)
    missed = cp.responses(times, np.array([clock[11]]), 2.5)
    nuisance = np.column_stack([pooled, missed, rng.normal(size=(326, 40))])
    nuisance = (nuisance - nuisance.mean(0)) / nuisance.std(0)
    feedback = cp.responses(times, rows.onset, rows.duration)
    x = np.column_stack([feedback - feedback.mean(0), nuisance])
    latency = rows.rt.to_numpy() - 0.75
    selected = rows.choice_onset.to_numpy() + latency
    frames = cp.responses(times, selected, 0.75)
    logs = folder.parent.parent / "logs" / subject
    logs.mkdir(parents=True, exist_ok=True)
    data = np.zeros(
        40,
        dtype=[
            (k, "O")
            for k in (
                "RT",
                "lapse",
                "RT_onset",
                "deckorder",
                "deckchoice",
                "decisionphase_onset",
                "feedback_onset",
            )
        ],
    )
    data["lapse"] = 1
    for j in range(40):
        data[j]["deckorder"] = np.arange(1, 4)
    for j, trial in enumerate(rows.trial.to_numpy()):
        data[trial - 1] = (
            latency[j],
            0,
            selected[j] + 0.01,
            np.arange(1, 4),
            rows.deck.iloc[j],
            rows.choice_onset.iloc[j],
            rows.onset.iloc[j],
        )
    log = logs / f"{subject}_{game[:3]}feedback_{scan}.mat"
    savemat(log, {"data": data})
    np.testing.assert_allclose(cp.frame_onsets(log, rows), selected)
    with pytest.raises(ValueError, match="Scanner clock mismatch"):
        cp.frame_onsets(log, rows.assign(rt=latency))
    pattern = np.eye(3)[rows.deck.to_numpy(int) - 1]
    # Strong, trial-specific feedback noise must be removed by the model.
    signal = (
        frames @ pattern
        + x @ rng.normal(size=(x.shape[1], 3)) * 5
        + rng.normal(0, 1e-5, (326, 3))
    )
    np.savez(
        folder / (key + "_fit.npz"),
        x=x,
        y=np.column_stack([signal, np.full(326, np.nan)]),
    )
    meta = dict(
        key=key,
        task=game,
        scan=scan,
        n=len(rows),
        TR=2,
        start=start,
        df6=262,
        df24=244,
        cosines=9,
        spikes=0,
        nonsteady=0,
    )
    return meta, bold, rows, raw


def test_cache_and_frame_timing(tmp_path):
    subject = "example"
    folder = tmp_path / "cache" / subject
    folder.mkdir(parents=True)
    np.savez(folder / "regions.npz", V1V2=[True, True, True, False])
    metadata, sources = [], {}
    for (game, run), scan in zip(cp.RUNS, [1, 3, 2, 4], strict=True):
        meta, bold, rows, raw = fake_run(folder, subject, game, run, scan)
        metadata.append(meta)
        sources[str(bold)] = cp.digest(bold)
    (folder / "done.json").write_text(json.dumps(metadata))
    (folder / "sources.json").write_text(json.dumps(sources))
    data, decks, audit = cp.load_person((tmp_path, subject, tmp_path / "logs"))
    assert len(data) == 4 and all(a["trials"] == 39 for a in audit)
    census = pd.DataFrame(audit).assign(index=0)
    cp.verify_census(tmp_path, [subject], census)
    for column in ("trials", "scan"):
        wrong = census.copy()
        wrong.loc[0, column] += 1
        with pytest.raises(ValueError, match="census"):
            cp.verify_census(tmp_path, [subject], wrong)
    for x, y in zip(data, decks, strict=True):
        np.testing.assert_allclose(x, np.eye(3)[y] - 1 / 3, atol=1e-3)
    np.testing.assert_allclose(cp.decode(data, decks, 1, draws=7)[:, 0], 1)
    with pytest.raises(ValueError, match="mismatch"):
        cp.verify_events(raw, rows.assign(deck=np.roll(rows.deck, 1)), game, run, scan)
    with pytest.raises(ValueError, match="sequence"):
        cp.verify_events(raw, rows, game, run, scan - 1)
    with pytest.raises(ValueError, match="mismatch"):
        cp.verify_events(raw, rows.assign(rt=rows.rt + 0.1), game, run, scan)


def test_all_folds_and_shuffles_against_primal_ridge():
    rng = np.random.default_rng(108)
    labels = [np.array([0] * (3 + i) + [1, 2, 1, 1, 1, 2]) for i in range(4)]
    data = [rng.normal(loc=i / 2, size=(len(y), 13)) for i, y in enumerate(labels)]
    scores = cp.decode(data, labels, 3, draws=4)
    assert scores.shape == (12, 5)
    assert cp.WITHIN.sum() == 4
    null = [cp.permute(y, 3, i, 4) for i, y in enumerate(labels)]
    for y, d in zip(labels, null, strict=True):
        np.testing.assert_array_equal(d[0], y)
        np.testing.assert_array_equal(np.sort(d), np.tile(np.sort(y), (5, 1)))
    for k, (i, j) in enumerate(cp.PAIRS):
        assert i != j
        scaler = StandardScaler().fit(data[i])
        train, test = scaler.transform(data[i]), scaler.transform(data[j])
        for p in range(5):
            target = np.eye(3)[null[i][p]]
            ridge = Ridge(alpha=train.shape[1], fit_intercept=False).fit(
                train, target - target.mean(0)
            )
            pred = ridge.predict(test).argmax(1)
            expect = balanced_accuracy_score(null[j][p], pred)
            assert scores[k, p] == pytest.approx(expect)


def test_absent_categories_and_equal_participants():
    y = [np.arange(10) % k for k in (2, 3, 3, 3)]
    result = cp.decode([np.eye(3)[a] for a in y], y, 0, draws=5)
    assert np.isnan(result).all(1).tolist() == [0 in pair for pair in cp.PAIRS]
    # Vary both the number of eligible pairs and the number of participants.
    scores = np.full((3, 12, 100), 0.2)
    scores[:, :, 0] = np.array([0.4, 0.5, 0.9])[:, None]
    scores[0, np.isnan(result[:, 0])] = np.nan
    scores[2, cp.WITHIN] = np.nan
    scores[:, :, 1] = scores[:, :, 0]
    scores[:, ~cp.WITHIN, 2:5] = 1
    rows = cp.summarize(scores)
    np.testing.assert_allclose(rows["mean"], [0.45, 0.6])
    np.testing.assert_array_equal(rows.n, [2, 3])
    np.testing.assert_array_equal(rows.lost_pairs, [6, 4])
    np.testing.assert_allclose(rows.p, [0.02, 0.05])
    np.testing.assert_allclose(rows.holm2, [0.04, 0.05])
    assert rows.success.tolist() == [True, False]
