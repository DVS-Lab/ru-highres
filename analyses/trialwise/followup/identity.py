"""Visual positive controls with four-way balanced accuracy and deck-stratified nulls."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cohorts import groups, frame, stats
from feedback import TASKS, check
from manuscript_stats import holm
from visual_control import shuffle_labels, fold, decode
from study import roots, put

DRAWS = 5000


def visual(job):
    i, f = job
    mask = np.load(f / "regions.npz")["V1V2"]
    result = []
    for k, (task, alphabet) in enumerate(TASKS.items()):
        rows = [frame(f, task, j) for j in [1, 2]]
        x = [np.load(f / f"{task}_{j}_24.npy")[:, mask] for j in [1, 2]]
        x = [a - a.mean(1, keepdims=True) for a in x]
        y = [np.array([alphabet.index(str(z)) for z in d.outcome]) for d in rows]
        check(all(len(np.unique(a)) == 4 for a in y), "Missing visual category")
        seed = [261242, i, k]
        rng = np.random.default_rng(seed)
        deck = [d.deck.to_numpy() for d in rows]
        labels = [
            shuffle_labels(a, b, rng, DRAWS) for a, b in zip(y, deck, strict=True)
        ]
        scores = np.stack(
            [fold(x[j], x[1 - j], labels[j], labels[1 - j])[0] for j in [0, 1]]
        )
        check(np.isfinite(scores).all(), "Visual accuracy")
        control = decode(x, y, deck, n=10, seed=seed)[0]
        np.testing.assert_allclose(scores[:, 0].mean(), control["balanced"])
        result.append(scores)
    return np.stack(result)


def main():
    o, w, *_ = roots()
    ids = groups()["complete"]
    with ProcessPoolExecutor(6) as pool:
        a = np.stack(list(pool.map(visual, enumerate(w / "cache" / s for s in ids))))
    np.save(o / "identity.npy", a)
    records = []
    for sample, g in groups().items():
        v = a[[ids.index(s) for s in g]]
        part = []
        for k, task in enumerate(TASKS):
            y = v[:, k].mean(1)
            null = y[:, 1:].mean(0)
            mc = (1 + (null >= y[:, 0].mean()).sum()) / (1 + len(null))
            part.append(
                dict(
                    sample=sample,
                    task=task,
                    train1=v[:, k, 0, 0].mean(),
                    train2=v[:, k, 1, 0].mean(),
                    shuffle_mean=null.mean(),
                    shuffle_upper=mc,
                    **stats(y[:, 0], 0.25, True),
                )
            )
        for r, p in zip(part, holm(np.array([p["p"] for p in part])), strict=True):
            r["holm2"] = p
        for r, p in zip(
            part, holm(np.array([p["shuffle_upper"] for p in part])), strict=True
        ):
            r["shuffle_holm2"] = p
        records.extend(part)
    put("identity", records)


if __name__ == "__main__":
    main()
