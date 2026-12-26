"""Fixed training-only ridge contrasts. Codes: loss 1, neutral 2, gain 3."""

import numpy as np

CLASSES = {
    "GN": (3, 2),
    "NL": (2, 1),
    "GL": (3, 1),
    "legacy": (3, 1),
    "salience": (3, 1, 2),
}


def select(d, model):
    return np.isin(d.outcome, CLASSES[model])


def balance(d, model):
    levels = CLASSES[model]
    y = d.outcome.to_numpy()
    if set(y) != set(levels):
        raise ValueError("Invalid or missing training level")
    positive = y != levels[-1]
    weights = np.ones(len(y))
    if model != "legacy":
        for k in levels:
            a = y == k
            weights[a] = (
                len(y) * 0.5 / (a.sum() * (len(levels) - 1 if k != levels[-1] else 1))
            )
    return weights, positive.astype(float) * 2 - 1


def residual(d, w, y):
    t = d.trial.to_numpy() / 45
    x = np.column_stack([np.ones(len(t)), d.ishigh, d.RT, t, t * t])
    root = np.sqrt(w)
    z = y - x @ (np.linalg.pinv(x * root[:, None]) @ (root * y))
    norm = np.linalg.norm(root * z)
    if norm < 1e-8:
        raise ValueError("Constant adjusted labels")
    return z / norm


def ridge(x, y, w):
    sd = np.sqrt(w @ (x * x) / w.sum())
    sd[sd < 1e-10] = 1
    z = x / sd * np.sqrt(w[:, None])
    return (
        z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)) * x.shape[1], y * np.sqrt(w))
    ) / sd


def train(runs, model, nuisance=False):
    xs = []
    ys = []
    weights = []
    for d, x in runs:
        use = select(d, model)
        d = d.loc[use]
        x = x[use]
        w, y = balance(d, model)
        center = np.average(x, axis=0, weights=w)
        xs.append(x - center)
        ys.append(y if nuisance else residual(d, w, y))
        weights.append(w)
    return ridge(np.vstack(xs), np.concatenate(ys), np.concatenate(weights)), center


def auc(pos, neg):
    if not len(pos) or not len(neg):
        raise ValueError("AUC requires both levels")
    return np.mean(pos[:, None] > neg, axis=(0, 1)) + 0.5 * np.mean(
        pos[:, None] == neg, axis=(0, 1)
    )


def performance(y, z, model):
    levels = CLASSES[model]
    neg = z[y == levels[-1]]
    pos = [z[y == v] for v in levels[:-1]]
    scores = [auc(x, neg) for x in pos]
    weights = [0.5 / len(pos)] * len(pos) + [0.5]
    if model == "legacy":
        weights = [len(x) / len(z) for x in pos + [neg]]
    mean = sum(w * x.mean() for w, x in zip(weights, pos + [neg]))
    scale = np.sqrt(
        sum(w * np.mean((x - mean) ** 2) for w, x in zip(weights, pos + [neg]))
    )
    delta = np.mean([x.mean() - neg.mean() for x in pos])
    result = dict(
        auc=np.mean(scores), separation=delta / scale if scale > 1e-10 else np.nan
    )
    if model == "salience":
        result.update(gain_auc=scores[0], loss_auc=scores[1])
    return result


def held(train_run, test_run, model, nuisance=False, blocks=False):
    d, x = train_run
    r, z = test_run
    scores = np.empty(len(r))
    code = (r.trial.to_numpy() - 1) // 9 if blocks else np.zeros(len(r))
    for k in np.unique(code):
        use = ((d.trial.to_numpy() - 1) // 9 != k) if blocks else np.ones(len(d), bool)
        w, m = train([(d.loc[use], x[use])], model, nuisance)
        rows = code == k
        scores[rows] = (z[rows] - m) @ w
    return scores


def rotations(a, b, model, rng, draws=2000):
    # Shift the feature sequence within eligible events, keeping label weights fixed.
    # Refit scaling for each distinct training offset; shift test scores independently.
    d, x = a
    r, z = b
    i, j = rng.integers(len(d), size=draws), rng.integers(len(r), size=draws)
    coefs = np.stack(
        [train([(d, np.roll(x, k, axis=0))], model)[0] for k in range(len(x))]
    )
    scores = (z @ coefs.T)[(np.arange(len(z))[:, None] - j) % len(z), i]
    levels = CLASSES[model]
    return np.mean(
        [
            auc(scores[r.outcome == code], scores[r.outcome == levels[-1]])
            for code in levels[:-1]
        ],
        axis=0,
    )


def common_maps(runs):
    # One equal-cell, nuisance-adjusted encoding operator for all three levels.
    x = []
    y = []
    weights = []
    for j, (d, m) in enumerate(runs):
        w = np.array([len(d) / (3 * (d.outcome == v).sum()) for v in d.outcome])
        code = np.eye(3)[d.outcome.to_numpy(int) - 1]
        t = d.trial.to_numpy() / 45
        nuisance = np.column_stack([d.ishigh, d.RT, t, t**2])
        block = np.zeros((len(d), 4 * len(runs)))
        block[:, 4 * j : 4 * j + 4] = nuisance - np.average(nuisance, axis=0, weights=w)
        x.append(np.column_stack([code, block]))
        y.append(m - np.average(m, axis=0, weights=w))
        weights.append(w)
    root = np.sqrt(np.concatenate(weights))[:, None]
    a = np.vstack(x) * root
    if np.linalg.matrix_rank(a) < a.shape[1]:
        raise ValueError("Encoding design rank")
    loss, n, g = (np.linalg.pinv(a) @ (np.vstack(y) * root))[:3]
    A, B, V, H = g - n, n - loss, (g - loss) / 2, (g + loss) / 2 - n
    np.testing.assert_allclose(A + B, 2 * V, atol=1e-10)
    np.testing.assert_allclose(A - B, 2 * H, atol=1e-10)
    return dict(linear_GN=A, linear_NL=B, linear_V=V, linear_H=H)
