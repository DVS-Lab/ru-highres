"""Small-sample paired summaries. Export aggregate values only."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t


def estimate(a, ref=0, flip=False):
    a = np.asarray(a, float)
    n = len(a)
    if a.shape != (n,) or n < 2 or not np.isfinite(a).all():
        raise ValueError("Incomplete participant contrast")
    mean = a.mean()
    se = a.std(ddof=1) / np.sqrt(n)
    ci = t.ppf(0.975, n - 1) * se
    z = (mean - ref) / se if se > 1e-13 else np.nan
    loo = (a.sum() - a) / (n - 1)
    res = dict(
        n=n,
        mean=mean,
        sem=se,
        low=mean - ci,
        high=mean + ci,
        ref=ref,
        t=z,
        p=2 * t.sf(abs(z), n - 1),
        above=int(sum(a > ref)),
        loo_min=loo.min(),
        loo_max=loo.max(),
    )
    if flip:
        v = np.zeros(1)
        for k in a - ref:
            v = np.r_[v + k, v - k]
        res["exact"] = (abs(v) >= abs(sum(a - ref)) - 1e-12).mean()
    return res


def holm(p):
    p = np.asarray(p)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite family")
    idx = p.argsort()
    q = np.empty(len(p))
    q[idx] = np.minimum(1, np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    return q


def paired_anchor(anchor, block, col):
    """Pair immutable reference scores by both person and target, including sensitivities."""
    vs = anchor.loc[block.index, col]
    gap = vs - block.anterior
    np.testing.assert_allclose(gap.mean(), vs.mean() - block.anterior.mean())
    return gap


def check_roster(audit, reference, ids):
    """Verify the frozen screen, counting overlapping failures only once."""
    regions = ["ventral", "dorsal", "anterior", "posterior"]
    if audit[["subject", "scan", "fd50", *regions]].isna().any().any():
        raise ValueError("Incomplete screening data")
    runs = audit.groupby("subject")
    if not (runs.size().eq(4) & runs.scan.nunique().eq(4)).all():
        raise ValueError("Expected four distinct runs per person")
    minimum = runs[regions].min()
    covered = minimum.ge(0.5).all(axis=1)
    motion = runs.fd50.max().gt(0.2 * 326)
    frozen = reference.set_index("region").loc[regions]
    np.testing.assert_allclose(minimum.min(), frozen["min"], rtol=0, atol=1e-8)
    assert frozen.people.eq(len(minimum)).all()
    assert frozen.passes.eq(covered.sum()).all()
    assert frozen.motion_fail.eq(motion.sum()).all()
    assert set(ids) == set(minimum.index[covered & ~motion])


def save(name, items):
    d = pd.DataFrame(items)
    if d.empty or set(d) & {"participant", "id", "subject", "path", "person", "sub"}:
        raise ValueError("Check aggregate schema")
    dest = Path(os.environ["O"]) / "export"
    dest.mkdir(exist_ok=True)
    d.to_csv(dest / (name + ".tsv"), sep="\t", index=False)
