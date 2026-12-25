"""Controlled overlap intervention, preserving per-map error and all design correlations."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

from geometry import N, evaluate, operating, schedule


def matched(cov, shared):
    # Two independent replicate sessions with identical trial support.
    # In the independent arm each condition comes from its own duplicate session.
    if shared:
        return cov
    return np.eye(16) * np.diag(cov)


def simulate(job):
    i, name, unequal, run = job
    rng = np.random.default_rng([261225, 705, i])
    design = np.stack(
        [schedule(rng, False, unequal, 2, 40, 8, 0.5, run, 0) for _ in range(N)]
    )
    rows = []
    for precision in (1, 2):
        # Half-map or mean of two independent equally precise estimates.
        # Move paired condition errors, never their variances.
        cov = design / precision
        shared = np.stack([matched(c, True) for c in cov])
        independent = np.stack([matched(c, False) for c in cov])
        np.testing.assert_array_equal(
            shared.diagonal(axis1=1, axis2=2), independent.diagonal(axis1=1, axis2=2)
        )
        roots = [np.linalg.cholesky(c) for c in (shared, independent)]
        stats = []
        for _ in range(40):
            z = rng.standard_normal((50, N, 16, 64))
            block = []
            for root in roots:
                noise = root @ z
                noise -= noise.mean(-1, keepdims=True)
                # Single run partition or two-run mean; same physical error within cells.
                x = noise[..., :8, :]
                x = np.concatenate([x[..., :4, :], noise[..., 8:12, :]], axis=-2)
                gram = x @ x.swapaxes(-1, -2) / 64
                idx = np.r_[0:4, 0:4, 4:8, 4:8]
                block.append(evaluate(gram[..., idx[:, None], idx])[..., :2])
            stats.append(np.stack([*block, block[0] - block[1]]))
        values = np.concatenate(stats, axis=1)
        for j, arm in enumerate(("shared", "independent", "paired_change")):
            for k, metric in enumerate(("D", "G")):
                rows.append(
                    dict(
                        design=name,
                        precision=precision,
                        arm=arm,
                        metric=metric,
                        variance=cov.diagonal(axis1=1, axis2=2).mean(),
                        **operating(values[j, ..., k], 0.0),
                    )
                )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = list(
            pool.map(
                simulate,
                [
                    (0, "balanced", False, 0.7),
                    (1, "unequal", True, 0.7),
                    (2, "design_only", True, 0.0),
                    (3, "balanced_clean", False, 0.0),
                ],
            )
        )
    pd.DataFrame(x for block in rows for x in block).to_csv(
        Path(os.environ["W"]) / "export/precision.tsv", sep="\t", index=False
    )
