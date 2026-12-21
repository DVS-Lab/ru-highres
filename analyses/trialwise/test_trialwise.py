"""Synthetic checks of temporal direction, feedback regressors and run separation."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta

from choices import score
from feedback import annotate, beliefs, evaluate, read_run
from pilot import decode, lss, responses


def sequence(pairs):
    return [dict(deck=d, outcome=o, trial=i + 1) for i, (d, o) in enumerate(pairs)]


def test_2016_example_and_four_outcomes():
    first = beliefs({k: 0 for k in "DKX"}, "DKX", "K")
    assert first["surprise_bits"] == pytest.approx(np.log2(3))
    again = beliefs({"D": 0, "K": 1, "X": 0}, "DKX", "K")
    assert again["surprise_bits"] == pytest.approx(1)
    # Only the observed category's marginal changes; verify KL by quadrature.
    expected = beta(3, 2).expect(lambda x: np.log2(beta.pdf(x, 3, 2) / beta.pdf(x, 2, 2)))
    assert again["update_bits"] == pytest.approx(expected)
    score = beliefs({k: 0 for k in "1234"}, "1234", "4")
    assert score["rpe"] == 1.5 and score["surprise_bits"] == 2


def test_timing_and_history():
    first = sequence([(1, "D"), (1, "D"), (2, "X"), (None, None), (2, "K")])
    second = sequence([(1, "D"), (3, "D")])
    result = annotate([first, second], "informative")
    assert result.stay_next[:2].tolist() == [1, 0]
    assert result.legacy_repeat[:2].tolist() == [0, 1]
    assert result.stay_next.iloc[2:5].isna().all()
    assert pd.isna(result.stay_next.iloc[-1])
    assert result.p_prior.iloc[1] == pytest.approx(2 / 5)
    assert result.p_prior.iloc[5] == pytest.approx(3 / 6)
    assert result.p_prior.iloc[6] == pytest.approx(1 / 4)
    assert result.exposure.iloc[4] == 1
    changed = annotate([sequence([(1, "D"), (1, "D"), (2, "K")])], "informative")
    assert changed.surprise_bits[:2].tolist() == result.surprise_bits[:2].tolist()


def test_invalid_pairs(tmp_path):
    path = tmp_path / "run.tsv"
    path.write_text("onset\tduration\ttrial_type\tresponse_time\n1\t1\tfeedback_Z\tn/a\n")
    with pytest.raises(ValueError, match="Unpaired"):
        read_run(path, "informative", 1)


def test_choice_alignment_and_held_out_participants():
    rng = np.random.default_rng(234)
    frames = []
    for person in range(6):
        runs = []
        for run in (1, 2):
            deck = 1
            rows = []
            for i, outcome in enumerate(rng.permutation(list("1234" * 10))):
                rows.append(dict(deck=deck, outcome=outcome, trial=i + 1, run=run, rt=1))
                if rng.random() > int(outcome) / 5:
                    deck = deck % 3 + 1
            runs.append(rows)
        frames.append(annotate(runs, "affective").assign(person=person))
    df = pd.concat(frames, ignore_index=True)
    summary = evaluate(df, "affective")
    assert summary["legacy"]["n"] == 6 * 40
    matched = summary["matched_high_minus_low"]
    assert matched["n"] == 6 * 2 * 39
    assert matched["outcome_before_choice"] > 0.4
    assert abs(matched["outcome_after_choice"]) < 0.2
    result = score(df, "affective")
    assert result["people"] == 6
    assert result["scores"]["points"]["gain"] > 0


def test_lss_matches_explicit_target_and_other_models():
    rng = np.random.default_rng(8)
    times = np.arange(100) * 2 + 0.97
    signal = rng.normal(size=(100, 7))
    conf = rng.normal(size=(100, 3))
    choices = np.arange(10) * 16 + 3
    events = pd.DataFrame(
        dict(
            choice_onset=choices,
            choice_duration=1.2,
            outcome=["1"] * 9 + [None],
            onset=choices + 6,
            duration=1,
        )
    )
    estimates, qc = lss(events, times, conf, signal)
    regressors = responses(times, choices[:-1] + 6, np.ones(9))
    choice = responses(times, choices, np.full(10, 1.2))
    for i, r in enumerate(regressors.T):
        design = np.column_stack(
            [
                r,
                regressors.sum(axis=1) - r,
                choice[:, :-1].sum(axis=1),
                choice[:, -1],
                np.ones(100),
                conf,
            ]
        )
        expected = np.linalg.lstsq(design, signal, rcond=None)[0][0]
        np.testing.assert_allclose(estimates[i], expected, atol=1e-8)
    assert qc["rank"] == 8


def test_decoder_uses_held_out_run_only_for_scoring():
    rng = np.random.default_rng(80)
    rows = pd.DataFrame(
        dict(
            run=np.repeat([1, 2], 40),
            trial=np.tile(np.arange(40) + 1, 2),
            rt=1,
            fd=0,
            exposure=0,
            deck=1,
            points=np.tile([1, 4, 2, 3], 20),
        )
    )
    patterns = rng.normal(size=(80, 6)) * 0.01 + rows.points.to_numpy()[:, None]
    scores = decode(rows, patterns, "points")
    assert [s["test_run"] for s in scores] == [1, 2]
    assert all(s["delta_mse"] > 0 for s in scores)
    patterns[40:] *= -1
    assert all(s["delta_mse"] < 0 for s in decode(rows, patterns, "points"))
