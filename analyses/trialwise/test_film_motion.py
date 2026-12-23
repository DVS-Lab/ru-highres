"""Synthetic checks for fixed trial scaling, pairing and the two sample definitions."""

import numpy as np
import pandas as pd
import pytest

from feat_lsa import design
from film_motion import validate
from film_motion_transfer import paired, summarize
from manuscript_stats import REGIONS
from pilot import MOTION
from review_nuisance import motion24


def test_expanded_design(tmp_path):
    rng = np.random.default_rng(555)
    labels = [f"outcome_{k}" for k in range(4)] + [
        "decisions",
        *MOTION,
        "framewise_displacement",
    ]
    x = pd.DataFrame(rng.normal(size=(326, len(labels))), columns=labels)
    x["intercept"] = 1
    x["motion_outlier00"] = (x.index == 10).astype(float)
    trials = pd.DataFrame({"trial": range(4)})
    old = design(x, trials, tmp_path)
    new = motion24(x)
    expanded = design(new, trials, tmp_path)
    validate(old, expanded)
    assert np.allclose(expanded[:, 4:].std(0), 1)
    assert np.allclose(new[MOTION[0] + "_d1_sq"], x[MOTION[0]].diff().fillna(0) ** 2)
    with pytest.raises(ValueError, match="Already expanded"):
        motion24(new)
    with pytest.raises(AssertionError):
        validate(old, expanded[::-1])


def test_paired_transfer():
    rng = np.random.default_rng(112)
    base = pd.DataFrame(
        [
            dict(
                subject=k,
                roi=r,
                train="both",
                programmed=rng.normal(),
                shift_pp=rng.normal(),
            )
            for k in range(19)
            for r in REGIONS
            if r != "anterior" or k < 14
        ]
    )
    base["programmed_minus_shift"] = base.programmed - base.shift_pp
    new = base.copy()
    new["programmed"] += rng.normal(size=len(base))
    new["shift_pp"] += rng.normal(size=len(base))
    new["programmed_minus_shift"] = new.programmed - new.shift_pp
    motion = pd.DataFrame(dict(subject=np.arange(19), lower_motion=np.arange(19) < 17))
    matched = paired(base, new.sample(frac=1, random_state=18))
    res = summarize(matched, motion)
    rows = res.query(
        "roi=='ventral' and metric=='programmed_minus_shift' and model=='motion24_minus_standard'"
    )
    assert sorted(rows.n) == [17, 19]
    keep = (base.roi == "ventral") & (base.subject < 17)
    diff = (new.programmed_minus_shift - base.programmed_minus_shift)[keep]
    assert rows[rows.n == 17]["mean"].item() == pytest.approx(diff.mean())
    assert (res.holm_four >= res.p).all()
    with pytest.raises(ValueError, match="mismatch"):
        paired(base, new.iloc[1:])
