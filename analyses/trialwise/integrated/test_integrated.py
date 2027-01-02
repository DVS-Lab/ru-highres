"""Synthetic checks only. No cohort files or host environment required."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_1samp
from learning import deficit, sequence, quiz, feedback, online, forecast
from summaries import check_roster, estimate, holm


@pytest.mark.parametrize("region", ["ventral", "dorsal", "anterior", "posterior"])
def test_screen_boundaries_and_overlap(region):
    regions = ["ventral", "dorsal", "anterior", "posterior"]
    audit = pd.DataFrame(
        {
            "subject": np.repeat(["pass", "motion", "both", "coverage"], 4),
            "scan": np.tile(np.arange(4), 4),
            "fd50": 65,
            **{k: 0.5 for k in regions},
        }
    )
    audit.loc[[4, 11], "fd50"] = 66
    audit.loc[[9, 12], region] = 0.49
    reference = pd.DataFrame(
        {
            "region": regions,
            "people": 4,
            "passes": 2,
            "motion_fail": 2,
            "min": [0.49 if k == region else 0.5 for k in regions],
        }
    )
    check_roster(audit, reference, ["pass"])
    with pytest.raises(AssertionError):
        check_roster(audit, reference, ["pass", "coverage"])
    with pytest.raises(ValueError, match="four distinct"):
        check_roster(audit.iloc[1:], reference, ["pass"])
    audit.loc[0, "fd50"] = np.nan
    with pytest.raises(ValueError, match="Incomplete"):
        check_roster(audit, reference, ["pass"])


def test_shift_and_exact():
    a = np.array([1.0, 2.0, -0.5, 2.0])
    assert estimate(a, flip=True)["exact"] == 4 / 16
    assert estimate(a)["p"] == pytest.approx(ttest_1samp(a, 0).pvalue)
    np.testing.assert_allclose(holm([0.03, 0.01, 0.02]), [0.04, 0.03, 0.04])
    np.testing.assert_allclose(deficit(np.array([4, 12, 14])), [9, -3, -6])
    with pytest.raises(ValueError):
        estimate([1, np.nan, 2])


def test_prefix_and_boundaries():
    r = np.array([0, 0, 1, 1])
    t = np.array([1, 3, 1, 2])
    y = np.array([0, 0, 1, 1])
    z = np.array([2, 2, 1, 1])
    x, _, _, ex, c = sequence(r, t, True, y, z)
    assert not x[0, 2, :, 2:4].any()
    assert not x[0, 1, :, 2].any()
    np.testing.assert_array_equal(ex[0, 2], [2, 0, 0])
    assert c[0, 2, 0, 0, 2] == pytest.approx(2.85)
    q, u = feedback(c[0, :, 2], y, z)
    np.testing.assert_allclose(q, [0.25, 0.4, 0.25, 0.4])
    assert np.all(u > 0)
    # Neither future labels nor a withheld person's outcomes enter earlier states.
    z[2:] = 3
    np.testing.assert_array_equal(c[:, :3], sequence(r, t, True, y, z)[4][:, :3])


def test_quiz_noninteger_and_symmetry():
    c = np.full((2, 3, 4), 1.0)
    c[1, 2, 1] = 2.85
    v, h = quiz(c)
    assert h[0] == pytest.approx(1) and h[1] < 1
    assert (v >= 0).all()
    np.testing.assert_allclose(v, quiz(c[:, ::-1])[0][:, ::-1], atol=1e-8)
    np.testing.assert_allclose(v, quiz(c, 80)[0], atol=1e-8)


def test_retention_out_of_sample():
    rng = np.random.default_rng(319)
    y = rng.integers(3, size=120)
    x = rng.normal(size=(120, 3, 4))
    cue = rng.normal(size=(120, 3, 3))
    people = np.repeat(np.arange(6), 20)
    test = people == 0
    p, q, k, w = forecast(x, cue, y, people, ~test, test)
    y[9:20] = (y[9:20] + 1) % 3
    new, q2, k2, w2 = forecast(x, cue, y, people, ~test, test)
    np.testing.assert_allclose(p[:10], new[:10])
    np.testing.assert_allclose(q[:10], q2[:10])
    np.testing.assert_allclose(p.sum(2), 1.0)
    assert k == k2 and w == w2
    np.testing.assert_allclose(online(np.full(3, 1 / 3), np.zeros((4, 3))), 1 / 3)


def test_regional_anchor_is_target_specific():
    import pandas as pd
    from summaries import paired_anchor

    orig = pd.DataFrame(dict(P=[0.2, 0.6], U=[-0.1, 0.3], strict=[0.02, 0.11]))
    alt = pd.DataFrame(dict(P=[0.1, 0.1], U=[0.2, 0.2], strict=[0.04, 0.03]))
    for data in (orig, alt):
        data["T"] = data.P - data.U
    d = orig - alt
    for k in ("P", "U", "strict", "T"):
        v = paired_anchor(orig, alt[[k]].rename(columns={k: "anterior"}).iloc[::-1], k)
        np.testing.assert_allclose(v, d[k].iloc[::-1])
    np.testing.assert_allclose(d["T"], d.P - d.U)
    assert not np.allclose(d["T"], orig.strict - alt["T"])
