"""Compare aligned and lagged motion controls with equal nuisance dimensions."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from source_order import setup, changes
from source_trials import load, projection_set, train, transfer
from study import put, infer
from manuscript_stats import tsv

MOTION = ["fd", "peak", "dv"]


def lag(d, i):
    out = d.copy()
    out[MOTION] = np.roll(d[MOTION].values, i, axis=0)
    return out


def person(arg):
    j, s = arg
    rng = np.random.default_rng(80900 + j)
    card, _, targets, _ = load(s)
    proj = projection_set(targets)
    v = []
    for d, x in card:
        use = d.outcome != 2
        d = d[use]
        bank = np.stack(
            [transfer(train(lag(d, i), x[use], True), proj) for i in range(len(d))]
        )
        # One observed alignment, then off-zero lags sampled per source.
        v.append(bank[np.r_[0, rng.integers(1, len(bank), size=5000)]])
    return changes(np.stack(v, axis=1))


def main():
    o, _, _, _, _, ids = setup()
    with ProcessPoolExecutor(5) as pool:
        data = list(pool.map(person, enumerate(ids)))
    ref = (
        tsv(o / "motion_scores.tsv")
        .query("method=='partial'")
        .set_index("subject")
        .loc[ids]
    )
    out = []
    for k in ("act", "ict", "contrast"):
        v = np.stack([a[k] for a in data])
        np.testing.assert_allclose(v[:, 0], ref[k], atol=1e-7)
        group = v[:, 1:].mean(0)
        diff = v[:, 0] - v[:, 1:].mean(1)
        out.append(
            dict(
                metric=k,
                aligned=v[:, 0].mean(),
                lagged=group.mean(),
                lagged_low=np.quantile(group, 0.025),
                lagged_high=np.quantile(group, 0.975),
                fraction_below=np.mean(group <= v[:, 0].mean()),
                **infer(diff),
            )
        )
    put("motion_alignment", pd.DataFrame(out))
    print("Alignment sensitivity complete")


if __name__ == "__main__":
    main()
