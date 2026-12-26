"""Check held mean discrimination after adjusting the unlabeled test run."""

import numpy as np
from loso import PAIRS, people, source, CLASSES, refits, jack, put
from sklearn.metrics import roc_auc_score


def score_scalar(sample, key):
    maps = []
    test = []
    for s, main, runs in sample:
        dirs = []
        scores = []
        for d, (x, *_) in runs:
            pos = d.trial.to_numpy() / 45
            m = np.column_stack([np.ones(len(d)), d.ishigh, d.RT, pos, pos**2])
            z = x - m @ np.linalg.lstsq(m, x, rcond=None)[0]
            dirs.append(source(d, x, key))
            lev = CLASSES[key]
            use = d.outcome.isin(lev)
            scores.append(roc_auc_score(d.outcome[use] == lev[0], z[use, 0]))
        maps.append(np.mean(dirs, 0))
        test.append(np.mean(scores))
    return np.stack(
        [
            0.5
            + np.sign(refits(np.stack(maps), i, np.ones(len(maps), bool)).ravel())
            * (v - 0.5)
            for i, v in enumerate(test)
        ]
    )


def main():
    rows = []
    b = {}
    for roi in ("joint", "striatum", "hippocampus", "ventral", "dorsal", "anterior"):
        sample = list(people(roi, True))
        for key in ("GN", "GL", "NL"):
            b[roi, key] = score_scalar(sample, key)
            rows.append(dict(roi=roi, model=key, **jack(b[roi, key], 0.5)))
    for a, c in PAIRS[:3]:
        for k in ("GN", "GL", "NL"):
            rows.append(dict(roi=a + "-" + c, model=k, **jack(b[a, k] - b[c, k])))
    put("adjusted_mean_auc", rows)
    print(
        "Held monetary mean after within-run guess, RT and position adjustment",
        len(rows),
    )


if __name__ == "__main__":
    main()
