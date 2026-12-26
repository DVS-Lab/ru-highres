"""Shared, validated four-run inputs and participant-level summaries."""

import os
from pathlib import Path
import numpy as np
from prepare import js
from study import roots, A, ICT, reader, infer
from feedback import check
from information_levels import add_frequency


def groups():
    _, w, *_ = roots()
    g = js(w / "groups.json")
    x = {
        "main": g["screen19"],
        "paired": js(Path(os.environ["CARD"]) / "eligible.json"),
        "complete": g["all21"],
    }
    check(
        [len(set(z)) for z in x.values()] == [19, 17, 21]
        and set(x["paired"]) < set(x["main"]) < set(x["complete"]),
        "Roster",
    )
    return x


def frame(f, task, j):
    d = reader(f, task, j)
    check(
        d.run.eq(j).all() and d.task.eq(task).all() and np.all(np.diff(d.trial) > 0),
        "Ordering",
    )
    if task == ICT:
        d = add_frequency(d)
        np.testing.assert_allclose(-np.log2(d.p_prior), d.surprise_bits)
    d["level"] = d.points if task == A else np.rint(d.programmed * 10)
    check(d.level.isin([1, 2, 3, 4]).all(), "Coding")
    return d


def exact(x):
    # Enumerate all signs in two blocks to avoid a 2**N by N array.
    def sums(a):
        z = np.zeros(1)
        for value in a:
            z = np.r_[z + value, z - value]
        return z

    x = np.asarray(x)
    a, b = np.array_split(x, 2)
    y = np.sort(sums(a))
    z = sums(b)
    target = abs(x.sum()) - 1e-12
    if target <= 0:
        return 1.0
    hits = (
        np.searchsorted(y, -target - z, side="right")
        + len(y)
        - np.searchsorted(y, target - z)
    )
    return hits.mean() / len(y)


def stats(a, ref=0.0, flip=False):
    result = infer(a, ref)
    if flip:
        result["exact"] = exact(np.asarray(a) - ref)
    return result
