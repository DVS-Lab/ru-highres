"""Synthetic controls for signed, unsigned and positive reference models."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

here = Path(__file__).resolve().parent
sys.path[:0] = list(
    map(
        str,
        [
            here,
            here.parent,
            here.parent / "pass2",
            here.parent / "cardgame",
            here.parent / "followup",
            here.parents[1] / "fieldmap_pilot",
            here.parents[1] / "pupil",
        ],
    )
)
from behavior_intake import observe, fixture, quiz_features, quiz_fit  # noqa: E402
from value_profile import components, profile, correlations  # noqa: E402
from value_ridge import balance, train, held, auc, performance, common_maps, rotations  # noqa: E402
from value_score import split  # noqa: E402
from value_targets import projector, convert, correlation  # noqa: E402
from value_summary import differences, pair  # noqa: E402
from value_recovery import simulate_run  # noqa: E402
from decode_card import fold  # noqa: E402
from design_support import audit  # noqa: E402
from loso import refits, features, jack, source, card_auc, monetary_bank  # noqa: E402
from loso_svm import predict, kernel_run  # noqa: E402
from loso_scalar import score_scalar  # noqa: E402
from striatal_expectedness import directions, interaction_cells  # noqa: E402
from striatal_history import history, held as predict_run, new_person, scores  # noqa: E402


def test_history_counts_only_prior_displays_and_distinguishes_decks():
    d = pd.DataFrame(
        dict(
            run=[1, 1, 1, 2, 2],
            trial=[1, 3, 5, 1, 2],
            deck=[1, 2, 1, 1, 1],
            outcome=list("DDDDK"),
            exposure=[0, 0, 1, 2, 3],
            programmed=[0.4, 0.3, 0.4, 0.4, 0.3],
            p_prior=[0.25, 0.25, 0.4, 0.5, 1 / 7],
            shift_pp=0.0,
        )
    )
    d["surprise_bits"] = -np.log2(d.p_prior)
    result = history(d)
    np.testing.assert_allclose(result.C, np.log2([1, 1, 2, 3, 1]))
    np.testing.assert_allclose(result.F, np.log2([1, 2, 3, 4, 1]))
    np.testing.assert_allclose(result.O, np.log2([1, 2, 2, 2, 1]))
    np.testing.assert_allclose(result.gap, [0, 1, 1, 0, 0])
    np.testing.assert_allclose(result.L, np.log2([0.25, 0.25, 0.4, 0.25, 0.2]))
    pd.testing.assert_frame_equal(history(d.iloc[:3]), result.iloc[:3])


def test_history_gap_is_a_paired_difference_not_a_correlation_of_differences():
    v = np.arange(8.0)
    p = np.eye(8) - 1 / 8
    np.testing.assert_allclose(scores(p, v, np.column_stack([v, -v])), [1, -1, 2])


def test_history_models_recover_known_signals_and_exclude_both_runs():
    rng = np.random.default_rng(19)
    data = []
    for i in range(7):
        runs = []
        for _ in range(2):
            x = rng.normal(size=(28, 2))
            y = x @ np.array([[1.0, 3.0, -2.0], [2.0, 4.0, -2.0]])
            runs.append((x, y if i else -y))
        data.append(runs)
    np.testing.assert_allclose(predict_run(*data[1]), 1.0)
    estimates = new_person(data)
    np.testing.assert_allclose(estimates[0], -3.0)
    np.testing.assert_allclose(estimates[1:, 1], 1.0)
    assert (estimates[1:, 0] < 1).all()


def test_expectedness_and_updating_interactions_are_paired():
    cells = np.array([[0.30, 0.20, -0.05], [0.10, 0.15, 0.04]])
    z = np.broadcast_to(cells[None, :, :, None], (5, 2, 3, 6))
    result = interaction_cells(z)
    np.testing.assert_allclose(result["VS_task"], 0.10)
    np.testing.assert_allclose(result["interaction"], 0.15)
    np.testing.assert_allclose(result["interaction_using_update"], 0.29)
    np.testing.assert_allclose(result["interaction_change"], -0.14)
    with pytest.raises(ValueError):
        interaction_cells(z[..., :-1])


def test_scalar_direction_changes_when_a_training_donor_is_deleted():
    w = np.array([4.0, -1.0, -1.0, -1.0, -0.5])
    signs = directions(w)
    assert signs[0, 0] == -1
    assert signs[1, 0] == 1 and signs[1, 1] == -1
    with pytest.raises(ValueError):
        directions(np.zeros_like(w))


def test_scalar_direction_is_learned_outside_the_test_person():
    sample = []
    for i in range(8):
        d, _ = cards(i)
        x = np.where(d.outcome == 3, 1.0, -1.0)[:, None]
        if i == 0:
            x = -x
        sample.append((i, {}, [(d, [x])]))
    estimates = score_scalar(sample, "GN")
    assert estimates.shape == (8, 9)
    assert not estimates[0].any()
    assert (estimates[1:] == 1).all()


def test_held_svm_uses_only_training_labels_and_matches_linear_libsvm():
    from sklearn.svm import SVC

    d, x = cards()
    z, w, y = kernel_run(d, x, "GN", True)
    train = np.arange(len(y) - 6)
    test = np.arange(len(y) - 6, len(y))
    rms = np.sqrt(np.sum(z[train] ** 2, axis=1).mean())
    expected = (
        SVC(kernel="linear", C=1.0, tol=1e-5)
        .fit(z[train] / rms, y[train], sample_weight=w[train] / w[train].mean())
        .decision_function(z[test] / rms)
    )
    y[test] = np.nan
    w[test] = np.nan
    actual = predict(z @ z.T, y, w, train, test)
    np.testing.assert_allclose(expected, actual, atol=1e-5)
    np.testing.assert_allclose(
        predict(1000 * (z @ z.T), y, w, train, test), actual, atol=1e-5
    )


def test_new_person_retraining_excludes_held_and_deleted():
    a = np.random.default_rng(0).normal(size=(9, 4, 8))
    train = np.arange(len(a)) < 7
    for i in range(len(a)):
        fit = refits(a, i, train)
        altered = a.copy()
        altered[i] = np.nan
        np.testing.assert_allclose(refits(altered, i, train), fit)
        for j in range(-1, len(a)):
            subset = [k for k in range(7) if k != i and k != j]
            np.testing.assert_allclose(fit[j + 1], a[subset].mean(0))
    x = np.broadcast_to(np.arange(9)[:, None], (9, 10))
    from scipy.stats import t

    assert jack(x)["high"] == pytest.approx(
        4 + t.ppf(0.975, 8) * np.arange(9).std(ddof=1) / 3
    )


def test_shared_pattern_and_schedule_guard():
    d, x = cards()
    x[:, 0] += 50 * (d.outcome == 3)
    valid = np.arange(16) != 4
    z = features(x, valid, False)
    np.testing.assert_allclose(z.sum(1), 0, atol=1e-12)
    assert not z[:, 4].any()
    np.testing.assert_allclose(features(x, valid, True)[:, 0], x[:, valid].mean(1))
    template = source(d, z, "GN", 0)
    z[d.trial <= 9, :] = 12345
    np.testing.assert_allclose(source(d, z, "GN", 0), template)
    bank = monetary_bank([(d, [x])], 0, [None, 0])
    assert card_auc(d, x @ bank[0], "GN") == 1
    np.testing.assert_allclose(bank[4], source(d, x, "GN", 0))


def cards(seed=1):
    rng = np.random.default_rng(seed)
    labels = rng.permutation([1] * 10 + [2] * 12 + [3] * 15)
    d = pd.DataFrame(
        dict(
            outcome=labels,
            trial=np.arange(1, 38),
            RT=rng.random(37),
            ishigh=rng.integers(0, 2, 37),
        )
    )
    x = rng.normal(size=(len(d), 16))
    return d, x - x.mean(axis=1, keepdims=True)


def test_correlations_use_every_person():
    rng = np.random.default_rng(1)
    keys = ["A", "B", "points", "expectedness", "programmed", "update"]
    x = {k: rng.normal(size=(17, 2)) for k in keys}
    result = pd.DataFrame(correlations(x)).set_index("term")
    assert result.n.eq(17).all()
    assert result.loc["A_stability", "estimate"] == pytest.approx(
        np.corrcoef(x["A"].T)[0, 1]
    )


def test_increments_and_out_of_run():
    for vals in [[-1, 0, 1], [0, 1, 0], [-0.5, 0, 1]]:
        c = components(vals)
        assert c["A"] + c["B"] == 2 * c["V"]
        assert c["A"] - c["B"] == 2 * c["H"]
        if vals[0] == -0.5:
            assert c["dollars_check"] == 0
    ordered = profile(np.tile([-1, 0, 1], (2, 1)))
    peak = profile(np.tile([0, 1, 0], (2, 1)))
    assert (
        ordered["error_difference"] > 0
        and peak["error_difference"] < 0
        and peak["salience_slope"] < 0
    )
    assert profile(np.tile([-0.5, 0, 1], (2, 1)))["dollars"] < 1e-15


@pytest.mark.parametrize("model,exclude", [("GN", 1), ("NL", 3), ("GL", 2)])
def test_filter_before_scaling(model, exclude):
    d, x = cards()
    ref = train([(d, x)], model)[0]
    x[d.outcome == exclude] = 1e8
    np.testing.assert_allclose(train([(d, x)], model)[0], ref)
    with pytest.raises(ValueError):
        train([(d[d.outcome == exclude], x[d.outcome == exclude])], model)


def test_no_test_or_target_leakage():
    a, b = split([cards(), cards(2)], "GN")
    old = train([a], "GN")[0]
    pred = held(a, b, "GN")
    d, x = b
    d = d.assign(outcome=4 - d.outcome)
    np.testing.assert_array_equal(pred, held(a, (d, x), "GN"))
    x[0] *= 500
    np.testing.assert_allclose(held(a, (d, x), "GN")[1:], pred[1:])
    np.testing.assert_array_equal(train([a], "GN")[0], old)
    z = rotations(a, b, "GN", np.random.default_rng(1), 17)
    assert z.shape == (17,) and np.all((z >= 0) & (z <= 1))


def test_orientation_aggregate_and_ties():
    d, x = cards()
    w, y = balance(d, "salience")
    assert w.sum() == pytest.approx(len(y))
    for v, p in [(1, 0.25), (2, 0.5), (3, 0.25)]:
        assert w[d.outcome == v].sum() / w.sum() == pytest.approx(p)
    z = d.outcome.to_numpy()
    p = performance(z, (z == 3).astype(float), "salience")
    assert p["auc"] == 0.75 and p["gain_auc"] == 1 and p["loss_auc"] == 0.5
    assert auc(np.array([1, 2]), np.array([2, 3])) == 0.125
    assert auc(np.array([1]), np.array([1])) == 0.5
    with pytest.raises(ValueError):
        auc(np.array([]), np.array([1]))
    m = common_maps([cards(), cards(4)])
    np.testing.assert_allclose(m["linear_GN"], m["linear_V"] + m["linear_H"])
    np.testing.assert_allclose(m["linear_NL"], m["linear_V"] - m["linear_H"])


def test_prior_gl_and_chance():
    runs = [cards(j) for j in range(60)]
    aucs = []
    for a, b in zip(runs[::2], runs[1::2]):
        left, r = split([a, b], "legacy")
        z = held(left, r, "legacy")
        np.testing.assert_allclose(z, fold(left[1], r[1], left[0], r[0]), atol=1e-10)
        aucs.append(performance(r[0].outcome.to_numpy(), z, "legacy")["auc"])
    assert abs(np.mean(aucs) - 0.5) < 0.07


def test_constant_and_activity_without_transfer():
    d, x = cards()
    d = d.assign(deck=1, exposure=d.trial, rt=d.RT, fd=0, points=d.outcome)
    p = projector(d, "points")
    y = d.points.to_numpy()
    assert np.isnan(correlation(p, np.ones(len(d)), x[:, 0]))
    assert np.isnan(correlation(p, y, np.ones(len(d))))
    score = x[:, 0] + 10
    score -= p @ y * ((p @ y) @ score) / ((p @ y) @ (p @ y))
    assert abs(convert(d, "points", score)) < 1e-10
    b = train([(d, x)], "GN")[0]
    d["points"] = np.arange(len(d))
    np.testing.assert_array_equal(b, train([(d, x)], "GN")[0])


def test_pairing_and_missingness():
    data = pd.Series(
        [1, 3, 4, np.nan],
        index=pd.MultiIndex.from_tuples([("a", 1), ("b", 1), ("b", 2), ("a", 2)]),
    )
    y = pair(data, [1, 2])
    assert np.isnan(y["a"]) and y["b"] == 3.5
    m = {
        ("GN", "points"): y,
        ("GN", "U"): y * 0.5,
        ("NL", "points"): y * 0.1,
        ("NL", "U"): y * 0.2,
    }
    assert differences(m)["D_GN-NL"]["b"] == pytest.approx(2.1)


def test_quiz_and_history():
    d, p, q = fixture()
    x = observe(d, 3)
    assert x.loc[x.state != "shown", "forecast"].isna().all()
    assert not x.iloc[0].eligible
    assert (x.loc[x.state == "shown", "forecast"] > 0).all()
    t = quiz_features(x, p, q)
    assert len(quiz_fit(t)) == 6
    from behavior_intake import quiz_errors

    errors = quiz_errors(t)
    wrong = errors[errors.conflict]
    np.testing.assert_allclose(wrong.errors / wrong.questions, wrong.followed_history)
    require_omit = x[(x.state == "omission") | (x.state == "miss")]
    assert not require_omit.eligible.any() and require_omit.points.isna().all()
    with pytest.raises(ValueError):
        quiz_features(x, p.iloc[1:], q)
    edit = d[(d.state == "shown") & (d.person == 0) & (d.scan == 3)].index[-1]
    d.loc[edit, "display"] = "2"
    np.testing.assert_allclose(
        x.forecast.iloc[:edit], observe(d, 3).forecast.iloc[:edit], equal_nan=True
    )


def test_observer_projection_and_conditional_recovery():
    d, _, _ = fixture(k=4)
    x = observe(d, 4)
    r = x[
        (x.person == 0) & (x.task == "ICT") & (x.run == 1) & (x.state == "shown")
    ].copy()
    rng = np.random.default_rng(1)
    from archive_bins import programmed

    r = r.assign(
        programmed=[programmed(a.deck, a.display) / 10 for a in r.itertuples()],
        outcome=r.display,
        p_prior=r.forecast,
        surprise_bits=r.surprise,
        shift_pp=rng.normal(size=len(r)),
        experienced=r.forecast,
        fd=rng.random(len(r)),
        legacy_level=rng.integers(1, 5, len(r)),
    )
    assert len(list(audit(r, "informative"))) > 9
    noise = rng.normal(size=(len(r), 1000))
    for k in ["U", "S"]:
        a = simulate_run(r, k, noise, "raw", k, 0)
        b = simulate_run(r, k, noise, "residual", k, 0.25)
        assert abs(a.mean()) < 0.025 and b.mean() > 0.20
        np.testing.assert_allclose(convert(r, "E", noise), -convert(r, "S", noise))
