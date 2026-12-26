"""Outcome definitions, run conditioning and common scoring for real and simulated scores."""

import numpy as np
from continuous import controls
from study import A


def target(d, k):
    if k == "points":
        return d.points.to_numpy(float)
    if k == "extreme":
        return np.abs(d.points.to_numpy(float) - 2.5)
    if k == "C":
        return -np.log2((d.exposure.to_numpy() + 4) * d.p_prior.to_numpy())
    if k == "E":
        return -target(d, "S")
    col = {
        "S": "surprise_bits",
        "P": "programmed",
        "Q": "p_prior",
        "U": "shift_pp",
        "U_unique": "shift_pp",
        "count": "exposure",
        "rank": "legacy_level",
        "experienced": "experienced",
    }
    return d[col[k]].to_numpy(float)


def projector(d, k, mode="adjusted"):
    act = k in ("points", "extreme")
    x = controls(d, "points" if act else "shift_pp", "feedback", True)
    if not act:
        if mode.startswith("no_exposure"):
            x = np.delete(x, 4, axis=1)
        else:
            x = np.column_stack([x, np.log1p(d.exposure)])
        if k == "U_unique":
            x = np.column_stack([x, d.programmed, d.surprise_bits])
        if mode.endswith("_count"):
            x = np.column_stack([x, target(d, "C")])
    if mode == "raw":
        x = x[:, :1]
    return np.eye(len(d)) - x @ np.linalg.pinv(x, rcond=1e-10)


def correlation(p, y, scores):
    """Trials along first axis. Both brain and target use the same residual space."""
    y = y - y.mean()
    a = p @ y
    z = p @ scores
    norm = np.linalg.norm(z, axis=0)
    ok = (np.trace(p) >= 4.99999) & (a @ a > 1e-6 * (y @ y)) & (norm > 1e-10)
    return np.divide(
        a @ z, np.linalg.norm(a) * norm, where=ok, out=np.full(np.shape(norm), np.nan)
    )


def targets(task):
    return (
        ["points", "extreme"]
        if task == A
        else ["U", "S", "P", "Q", "E", "U_unique", "C"]
    )


def convert(d, k, z, mode="adjusted"):
    return correlation(projector(d, k, mode), target(d, k), z)
