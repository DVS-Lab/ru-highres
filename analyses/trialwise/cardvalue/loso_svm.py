"""Fixed linear LIBSVM sensitivity with matched features across generalization tests."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from cohorts import groups
from study import A, ICT, put
from value_ridge import balance, select
from value_targets import convert
from value_data import save
from loso import people, jack, PAIRS, ROIS, TARGETS


def kernel_run(d, x, key, adjust):
    # Label-independent within-run centering, optionally projecting out behavior.
    t = d.trial.to_numpy() / 45
    conf = (
        np.column_stack([np.ones(len(d)), d.ishigh, d.RT, t, t * t])
        if adjust
        else np.ones((len(d), 1))
    )
    z = x - conf @ (np.linalg.pinv(conf) @ x)
    use = select(d, key)
    w, y = balance(d.loc[use], key)
    return z[use], w / len(w), y


def predict(gram, y, w, indices, test):
    w = w[indices]
    # Give C a common scale across ROI sizes without inspecting the test data.
    scale = gram[indices, indices].mean()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate training kernel")
    model = SVC(kernel="precomputed", C=1.0, tol=1e-5, max_iter=500000)
    model.fit(
        gram[np.ix_(indices, indices)] / scale, y[indices], sample_weight=w / w.mean()
    )
    if model.fit_status_:
        raise ValueError("Nonconverged SVM")
    return (gram[np.ix_(test, indices[model.support_])] / scale) @ model.dual_coef_[
        0
    ] + model.intercept_[0]


def metrics(guess, labels, tasks):
    result = {"auc": np.mean([roc_auc_score(labels[r], guess[r]) for r in labels])}
    for k in TARGETS:
        task = A if k == "points" else ICT
        result[k] = np.mean(
            [convert(tasks[task, i], k, guess[task, i]) for i in (1, 2)]
        )
    result["points-U"] = result["points"] - result["U"]
    return result


def foldset(x, w, y, sub, card, main, events, clean):
    # Only training-training and test-training blocks are ever indexed.
    gram = x @ x.T
    n = len(card)
    all_rows = np.arange(len(y))
    scores = {}
    within = {}
    for i, j in combinations_with_replacement(range(n), 2):
        ids = [i] if i == j else [i, j]
        train = all_rows[(sub >= 0) & ~np.isin(sub, ids)]
        pos = {k: dict(**card[k]) for k in ids}
        for k in ids:
            pos[k].update(main[k])
        test = np.concatenate([r for k in ids for r in pos[k].values()])
        out = np.full(len(y), np.nan)
        out[test] = predict(gram, y, w, train, test)
        for k in ids:
            vals = metrics(
                {r: out[v] for r, v in pos[k].items()},
                {r: y[v] for r, v in card[k].items()},
                events[k],
            )
            for term, value in vals.items():
                a = scores.setdefault(term, np.full((n, n + 1), np.nan))
                if i == j:
                    a[k, 0] = a[k, k + 1] = value
                else:
                    a[k, (j if k == i else i) + 1] = value
            if i == j and clean[k]:
                auc = []
                for r in card[k]:
                    ix = card[k][r]
                    other = next(v for key, v in card[k].items() if key != r)
                    auc.append(roc_auc_score(y[ix], predict(gram, y, w, other, ix)))
                within[k] = np.mean(auc)
    return scores, within


def fit(sample, key, adjust):
    fields = []
    card = []
    main = []
    events = []
    start = 0
    for i, (s, targets, runs) in enumerate(sample):
        card.append({})
        main.append({})
        events.append({})
        for j, (d, values) in enumerate(runs):
            x, w, y = kernel_run(d, values[0], key, adjust)
            fields.append((x, w / len(runs), y, np.full(len(y), i)))
            card[i][str(j)] = np.arange(start, start + len(x))
            start += len(x)
        for task, (d, x) in targets.items():
            fields.append((x, np.zeros(len(x)), np.zeros(len(x)), np.full(len(x), -1)))
            main[i][task] = np.arange(start, start + len(x))
            events[i][task] = d
            start += len(x)
    clean = np.array([s in groups()["paired"] for s, _, _ in sample])
    scores, within = foldset(
        *(np.concatenate(v) for v in zip(*fields)), card, main, events, clean
    )
    common = np.flatnonzero(clean)
    across = scores["auc"][common][:, np.r_[0, common + 1]]
    # Membership of supplementary subjects held fixed for this matched comparison.
    intra = np.array([within[k] for k in common])[:, None] * np.ones_like(across)
    scores.update(
        matched_across=across, matched_within=intra, across_minus_within=across - intra
    )
    return scores


def region(job):
    roi, adjust = job
    sample = list(people(roi, False))
    data = {}
    for key in ("GN", "GL"):
        for k, v in fit(sample, key, adjust).items():
            data[key, k] = v
    for k in ("points", "points-U", "auc"):
        data["GN-GL", k] = data["GN", k] - data["GL", k]
    print("Verified", roi, adjust, flush=True)
    return (roi, "adjusted" if adjust else "raw"), data


def main():
    with ProcessPoolExecutor(8) as pool:
        d = dict(pool.map(region, [(k, b) for k in ROIS for b in (True, False)]))
    for a, b in PAIRS:
        for mode in ("adjusted", "raw"):
            d[a + "-" + b, mode] = {k: x - d[b, mode][k] for k, x in d[a, mode].items()}
    results = []
    private = []
    for (roi, mode), table in d.items():
        for (model, term), x in table.items():
            meta = dict(roi=roi, mode=mode, model=model, term=term)
            baseline = (
                0.5
                if term in ("auc", "matched_across", "matched_within")
                and "-" not in roi
                and "-" not in model
                else 0.0
            )
            results.append(dict(**meta, **jack(x, baseline)))
            private.extend(dict(**meta, fold=i, score=v) for i, v in enumerate(x[:, 0]))
    save("svm_folds", private)
    put("linear_svm", pd.DataFrame(results))
    print("Complete fixed SVM comparison")


if __name__ == "__main__":
    main()
