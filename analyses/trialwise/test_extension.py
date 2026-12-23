"""Synthetic checks for the disjoint cohort extension and postscan inventory."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from extension_film import orders
from extension_scores import aggregate, MODELS, VISUAL
from feedback import TASKS
from manuscript_stats import REGIONS
from postscan_inventory import inventory


def test_task_order_not_inferred_from_id():
    events = pd.DataFrame(
        [
            dict(person=s, points_first=k, task=t, run=r)
            for s, k in [("a", 1), ("b", 0)]
            for t in TASKS
            for r in (1, 2)
        ]
    )
    old = {"a": {"affective": 1, "informative": 2}}
    assert orders(events, old, ["b"]) == {"b": {"affective": 2, "informative": 1}}
    with pytest.raises(ValueError, match="Repeated"):
        orders(events, old, ["a", "b"])
    with pytest.raises(ValueError, match="order"):
        orders(events.iloc[:-1], old, ["b"])


def test_region_pairing_and_sensitivity():
    ids = list("abcde")
    motion = pd.DataFrame(
        dict(
            subject=ids,
            max_frames_over_half_mm=[1, 2, 3, 4, 80],
            lower_motion=[True] * 4 + [False],
        )
    )
    rsa = pd.DataFrame(
        [
            dict(
                subject=s,
                roi=r,
                model=m,
                coverage=[1, 1, 0.7, 0.2, 1][i] if r == "anterior" else 1,
                independent_difference=i * 0.01,
                independent_average=i * 0.02,
                pooled_difference=i * 0.03,
            )
            for i, s in enumerate(ids)
            for r in (*REGIONS, VISUAL)
            for m in ("programmed", "count_rank")
        ]
    )
    scores = pd.DataFrame(
        [
            dict(
                subject=s,
                model=m,
                train=t,
                roi=r,
                programmed=i * j / 20,
                shift_pp=0,
                programmed_minus_shift=i * j / 20,
            )
            for i, s in enumerate(ids)
            for m in MODELS
            for j, r in enumerate(REGIONS, 1)
            for t in (*TASKS, "both")
        ]
    )
    regions, overview = aggregate(rsa, scores.iloc[::-1], motion)
    pairs = regions.query("model=='motion24' and contrast=='ventral_minus_anterior'")
    assert pairs.n.tolist() == [3, 4, 5, 2, 3, 4]
    assert pairs["mean"].iloc[2] == pytest.approx(0.3)
    assert overview.query("roi=='ventral' and sample=='all'").n.eq(5).all()
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate(rsa, scores.iloc[1:], motion)
    scores.loc[0, ["programmed", "programmed_minus_shift"]] = 0.5
    with pytest.raises(AssertionError):
        aggregate(rsa, scores, motion)


def test_find_renamed_and_archived_files(tmp_path):
    file = tmp_path / "renamed.bin"
    savemat(file, dict(accuracy=np.zeros(12), trialease=np.ones(12)))
    with ZipFile(tmp_path / "backup.zip", "w") as z:
        z.write(file, "copy.mat")
    data = np.zeros(
        108, dtype=[(name, float) for name in ("exchange", "price", "condition")]
    )
    savemat(tmp_path / "unknown.mat", dict(data=data))
    savemat(tmp_path / "other.mat", dict(data=np.ones(10)))
    rows = list(inventory([tmp_path]))
    assert sorted(row["kind"] for row in rows) == ["bonus_candidate"] * 2 + [
        "wtp_candidate"
    ]
    assert len({row["sha256"] for row in rows}) == 2
