"""New-participant template decoding; each omission refits the group template."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np
from scipy.stats import t
from cohorts import groups
from manuscript_stats import tsv
from feedback import check
from study import A, ICT, KEYS, put
from value_data import OUT, CARD, G, save
from value_ridge import balance, residual, select, CLASSES, auc
from value_targets import projector, target, convert

MODELS = ("GN", "NL", "GL", "salience")
TARGETS = ("points", "U", "S", "P", "Q")
ROIS = (
    "joint",
    "striatum",
    "hippocampus",
    "ventral",
    "anterior",
    "dorsal",
    "posterior",
    "visual",
)
PAIRS = (
    ("striatum", "hippocampus"),
    ("ventral", "anterior"),
    ("ventral", "dorsal"),
    ("anterior", "posterior"),
    ("joint", "visual"),
)


def features(x, valid, mean):
    if valid.sum() < 10:
        raise ValueError("Insufficient support")
    z = x[:, valid].astype(float)
    m = z.mean(1, keepdims=True)
    if mean:
        return m
    a = np.zeros(x.shape, float)
    a[:, valid] = z - m
    return a


def scale(w):
    if w.shape[-1] == 1:
        return w
    norm = np.linalg.norm(w, axis=-1, keepdims=True)
    if norm.min() < 1e-10:
        raise ValueError("Empty spatial direction")
    return w / norm


def source(d, x, key, block=None):
    use = select(d, key)
    if block is not None:
        use &= (d.trial.to_numpy() - 1) // 9 != block
    w, y = balance(d.loc[use], key)
    y = residual(d.loc[use], w, y)
    return scale((w * y) @ x[use])


def refits(bank, i, train):
    # Column zero: all eligible training people except i. Column j+1 also
    # excludes j. Never include the test row even in intermediate sums.
    donors = np.flatnonzero(train & (np.arange(len(bank)) != i))
    if len(donors) < 3:
        raise ValueError("Insufficient donors")
    weights = np.ones((len(bank) + 1, len(donors)))
    weights[donors + 1, np.arange(len(donors))] = 0
    weights /= weights.sum(1, keepdims=True)
    return (weights @ bank[donors].reshape(len(donors), -1)).reshape(
        (-1, *bank.shape[1:])
    )


def card_auc(d, scores, k):
    codes = CLASSES[k]
    neg = scores[d.outcome == codes[-1]]
    return np.mean([auc(scores[d.outcome == c], neg) for c in codes[:-1]], axis=0)


def jack(x, ref=0.0):
    n, m = x.shape
    if n < 4 or m != n + 1 or not np.isfinite(x).all():
        raise ValueError("Incomplete folds")
    full = x[:, 0].mean()
    reduced = (x[:, 1:].sum(0) - np.diag(x[:, 1:])) / (n - 1)
    se = np.sqrt((n - 1) * np.mean((reduced - reduced.mean()) ** 2))
    width = t.ppf(0.975, n - 1) * se
    p = 2 * t.sf(abs(full - ref) / se, n - 1) if se > 1e-12 else np.nan
    return dict(
        n=n,
        mean=full,
        low=full - width,
        high=full + width,
        approx_p=p,
        reference=ref,
        above=(x[:, 0] > ref).sum(),
        delete_min=reduced.min(),
        delete_max=reduced.max(),
    )


def people(roi, mean):
    gap, rec = [Path(os.environ[k]) for k in ("GAP", "REC")]
    f = OUT / "aligned"
    mask = np.load(f / "atlas.npz")[roi]
    table = tsv(CARD / "trials.tsv")
    paired = groups()["paired"]
    for s in groups()["main"]:
        with np.load(f / (s + ".npz")) as a:
            main = {}
            valid = np.logical_and.reduce(
                [a[f"{task}_{i}_ok"][mask] for task, i in KEYS]
            )
            for task, i in KEYS:
                d = table[
                    (table.subject == s) & (table.task == task) & (table.run == i)
                ]
                main[task, i] = (d, features(a[f"{task}_{i}"][:, mask], valid, mean))
            runs = []
            for i in (1, 2):
                if "card" + str(i) not in a:
                    continue
                path = (G if s in paired else rec) / "labels" / f"{s}_{i}.tsv"
                if not path.exists():
                    path = gap / "jobs" / s / f"labels{i}.tsv"
                d = tsv(path).dropna(subset=["outcome"]).reset_index(drop=True)
                values = []
                for key in ("card", "film") if s in paired else ("card",):
                    stem = key + str(i)
                    z = features(a[stem][:, mask], a[stem + "_ok"][mask], mean)
                    check(len(d) == len(z), "CardGame row mismatch")
                    values.append(z)
                runs.append((d, values))
        yield s, main, runs


def target_bank(main):
    templates = [
        np.mean(
            [scale(main[A, i][1].mean(0) - main[ICT, i][1].mean(0)) for i in (1, 2)], 0
        )
    ]
    for key in TARGETS:
        t = A if key == "points" else ICT
        vectors = []
        for i in (1, 2):
            d, x = main[t, i]
            y = projector(d, key) @ target(d, key)
            vectors.append(scale(y @ x / np.linalg.norm(y)))
        templates.append(np.mean(vectors, 0))
    return np.stack(templates)


def monetary_bank(runs, m, blocks):
    parts = []
    for d, values in runs:
        x = values[m]
        parts.append(np.stack([source(d, x, k, b) for b in blocks for k in MODELS]))
    return np.mean(parts, 0)


def assign(out, model, key, x):
    out[model, key] = np.mean(x, axis=0)


def test_target(main, coef):
    out = {}
    scores = {
        k: x @ coef.transpose(2, 0, 1).reshape(len(coef[0, 0]), -1)
        for k, (_, x) in main.items()
    }
    # The first column in each refit is the task-identity template.
    scores = {k: v.reshape(len(v), len(coef), -1) for k, v in scores.items()}
    assign(
        out,
        "task",
        "auc",
        [auc(scores[A, i][:, :, 0], scores[ICT, i][:, :, 0]) for i in (1, 2)],
    )
    for j, k in enumerate(TARGETS, 1):
        task = A if k == "points" else ICT
        assign(
            out,
            "same_target",
            k,
            [convert(main[task, i][0], k, scores[task, i][:, :, j]) for i in (1, 2)],
        )
    return out


def test_source(main, runs, coef, blocks):
    out = {}
    held = []
    for d, values in runs:
        x = values[0]
        y = x - x.mean(0)
        z = (y @ coef.transpose(2, 0, 1).reshape(x.shape[1], -1)).reshape(
            len(x), len(coef), -1
        )
        idx = (d.trial.to_numpy(int) - 1) // 9
        held.append(
            (
                d,
                z[:, :, :4],
                np.stack(
                    [z[np.arange(len(x)), :, 4 + 4 * idx + j] for j in range(4)], axis=2
                )
                if blocks
                else None,
            )
        )
    for j, key in enumerate(MODELS):
        assign(out, key, "auc", [card_auc(d, z[:, :, j], key) for d, z, _ in held])
        if blocks:
            assign(
                out,
                key,
                "block_auc",
                [card_auc(d, v[:, :, j], key) for d, _, v in held],
            )
        for k in TARGETS:
            task = A if k == "points" else ICT
            assign(
                out,
                key,
                k,
                [
                    convert(d, k, x @ coef[:, j].T)
                    for (name, _), (d, x) in main.items()
                    if name == task
                ],
            )
        for k in TARGETS[1:]:
            out[key, "points-" + k] = out[key, "points"] - out[key, k]
    for other in MODELS[1:]:
        for target_name in ("points", "points-U", "auc"):
            out["GN-" + other, target_name] = (
                out["GN", target_name] - out[other, target_name]
            )
    return out


def score(job):
    roi, mean = job
    sample = list(people(roi, mean))
    n = len(sample)
    clean = np.array([s in groups()["paired"] for s, _, _ in sample])
    check(n == 19 and clean.sum() == 17, "Roster")
    all_people = np.ones(n, bool)
    models = np.stack([target_bank(main) for _, main, _ in sample])
    blocks = [None, *range(5)]
    card = np.stack([monetary_bank(r, 0, blocks) for _, _, r in sample])
    intact = np.zeros_like(card[:, :4])
    for i in np.flatnonzero(clean):
        intact[i] = monetary_bank(sample[i][2], 1, [None])
    results = []
    for i, (_, main, runs) in enumerate(sample):
        out = {}
        for mode, bank, train in [
            ("GLS", card, all_people),
            ("intact", intact, clean),
            ("main", models, all_people),
        ]:
            coef = refits(bank, i, train)
            v = (
                test_target(main, coef)
                if mode == "main"
                else test_source(main, runs, coef, mode == "GLS")
            )
            for (model, target_name), x in v.items():
                out[mode, model, target_name] = x
        results.append(out)
    print("All folds", roi, mean, flush=True)
    return (roi, "mean" if mean else "pattern"), {
        k: np.stack([v[k] for v in results]) for k in results[0]
    }


def summarize(outputs):
    results = []
    people = []
    ids = groups()["main"]

    def add(roi, kind, key, x, paired=False):
        bank, model, term = key
        meta = dict(roi=roi, feature=kind, bank=bank, model=model, term=term)
        baseline = (
            0.5 if not paired and term.endswith("auc") and "-" not in model else 0.0
        )
        results.append(dict(**meta, **jack(x, baseline)))
        people.extend(dict(subject=s, **meta, score=x[i, 0]) for i, s in enumerate(ids))

    for (roi, kind), scores in outputs.items():
        for key, x in scores.items():
            add(roi, kind, key, x)
            if kind == "pattern":
                add(roi, "pattern-mean", key, x - outputs[roi, "mean"][key], True)
    for a, b in PAIRS:
        for kind in ("pattern", "mean"):
            for key, x in outputs[a, kind].items():
                add(a + "-" + b, kind, key, x - outputs[b, kind][key], True)
    save("loso_people", people)
    put("new_person", results)


def main():
    with ProcessPoolExecutor(5) as pool:
        data = dict(
            pool.map(score, [(roi, mean) for roi in ROIS for mean in (False, True)])
        )
    summarize(data)
    print("Complete new-person fits including deletion refits")


if __name__ == "__main__":
    main()
