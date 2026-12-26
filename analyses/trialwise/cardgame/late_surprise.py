"""Challenge the late order effect with matched surprise and repetition controls."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from learning_history import DRAWS, norm, starting, letters
from learning_pairs import allocations
from late_models import clean, difference
from manuscript_stats import tsv
from main_context import original
from searchlight import predict
from study import put
from transfer import A, ICT, centered, targets_for


def matched(q, y, s, rng, n):
    """Preserve correlations with both original targets and the residual length."""
    v = clean(q, list(y.T))
    orth = v @ s
    rotate = norm(v @ rng.normal(size=(len(s), n)))
    synthetic = (s - orth)[:, None] + rotate * np.linalg.norm(orth)
    np.testing.assert_allclose(
        y.T @ synthetic, np.tile(y.T @ s[:, None], (1, n)), atol=1e-8
    )
    np.testing.assert_allclose(np.linalg.norm(synthetic, axis=0), 1, atol=1e-8)
    return np.column_stack([s, synthetic])


def residual(x, b):
    return x - b * (b * x).sum(axis=0)


def parts(x, q, labels):
    """One precomputed ACT readout and the linear reverse target operator."""
    a, b = x
    points, qa = labels
    k = np.array([a.shape[-1]])
    f = q @ predict(a, b, points, k)[0]
    reverse = qa @ predict(b, a, q, k)[0]

    def score(z, w=None):
        v = f if w is None else residual(f, w)
        z = norm(z)
        return ((norm(v) * z).sum(0) + points.T @ norm(reverse @ z))[0] / 2

    return score


def draw_scores(x, q, labels, y, s):
    score = parts(x, q, labels)
    p, u = y.T

    # Strict: remove the other target, then S orthogonalized to that target.
    def component(a, b):
        s2 = norm(residual(s, b[:, None]))
        z = norm(residual(residual(a[:, None], b[:, None]), s2))
        points, qa = labels
        k = np.array([x[0].shape[-1]])
        f = residual(q @ predict(x[0], x[1], points, k)[0], b[:, None])
        v = norm(residual(f, s2))
        rev = norm(qa @ predict(x[1], x[0], z, k)[0])
        return ((z * v).sum(0) + points.T @ rev)[0] / 2

    return dict(
        surprise=score(s),
        remove_S=score(residual(p[:, None], s), s) - score(residual(u[:, None], s), s),
        strict=component(p, u) - component(u, p),
    )


def person(job):
    f, i = job
    first, d, a = [tsv(f / f"{t}_{j}.tsv") for t, j in [(ICT, 1), (ICT, 2), (A, 2)]]
    (y, p), _ = targets_for(d, ICT)
    (points, qa), _ = targets_for(a, A)
    q = p[0]
    labels = points, qa[0]
    y = y[:, :2]
    s = norm(q @ d.surprise_bits.values)
    with np.load(f / "regions.npz") as masks:
        x = [
            centered(np.load(f / f"{t}_2_24.npy", mmap_mode="r")[:, masks["ventral"]])[
                None
            ]
            for t in (A, ICT)
        ]
    z = matched(q, y, s, np.random.default_rng([261235, i]), DRAWS)
    draws = draw_scores(x, q, labels, y, z)
    counts = starting(first, np.random.default_rng([261234, i]), DRAWS)
    deck, k = letters(d)
    prior = d.groupby(["deck", "outcome"]).cumcount().values
    log_counts = np.log2(counts[:, deck, k] + prior)
    denominator = np.log2(4 + d.exposure.to_numpy())
    history = norm(q @ (denominator - log_counts).T)
    np.testing.assert_allclose(history[:, 0], s, atol=1e-8)
    draws["history"] = parts(x, q, labels)(history)
    rep = norm(q @ np.log1p(prior))
    v = clean(q, [rep])
    w = clean(qa[0], [np.log1p(a.groupby(["deck", "outcome"]).cumcount().values)])
    adjusted = norm(w @ points)

    def T(proj, act):
        return -np.diff(parts(x, proj, act)(norm(proj @ y)))[0]

    scores = dict(
        ACT_repeat=T(q, (adjusted, w)),
        ICT_repeat=T(v, labels),
        both_repeat=T(v, (adjusted, w)),
        surprise_after_repeat=parts(x, v, labels)(norm(v @ s[:, None]))[0],
        surprise_after_repeat_both=parts(x, v, (adjusted, w))(norm(v @ s[:, None]))[0],
        r_S_repeat=s @ rep,
        r_S_U=s @ y[:, 1],
        r_S_P=s @ y[:, 0],
        unique_S=np.linalg.norm(clean(q, list(y.T)) @ s) ** 2,
        fraction_S_after_repeat=np.linalg.norm(v @ s) ** 2,
    )
    return draws, scores


def main():
    w, _, first = original()
    o = Path(os.environ["O"])
    g = (~first).values
    with ProcessPoolExecutor(6) as pool:
        sims, values = zip(
            *pool.map(
                person, [(w / "cache" / s, i) for i, s in enumerate(first.index)]
            ),
            strict=True,
        )
    weights = allocations(g)
    previous = tsv(o / "surprise_folds.tsv").query(
        "pair==34 and roi=='VS' and metric!='P' and metric!='U'"
    )
    rows = []
    for name in sims[0]:
        z = np.stack([v[name] for v in sims])
        label = "surprise" if name == "history" else name
        observed = (
            previous[previous.spec == label]
            .set_index("subject")
            .loc[first.index, "both"]
        )
        np.testing.assert_allclose(z[:, 0], observed, atol=1e-8)
        gap = z[g].mean(0) - z[~g].mean(0)
        diff = z[:, 0] - z[:, 1:].mean(1)
        null = gap[1:]
        rows.append(
            dict(
                spec=name,
                actual=gap[0],
                mean=null.mean(),
                lower=np.quantile(null, 0.025),
                upper=np.quantile(null, 0.975),
                tail=(1 + np.sum(abs(null - null.mean()) >= abs(gap[0] - null.mean())))
                / len(gap),
                **difference(diff, g, weights),
            )
        )
    put("matched", rows)
    scores = pd.DataFrame(values)
    prev = (
        tsv(o / "habituation_folds.tsv")
        .query("spec=='repeat' and pair==34 and metric=='T' and roi=='VS'")
        .set_index("subject")
    )
    np.testing.assert_allclose(
        scores.both_repeat, prev.loc[first.index, "both"], atol=1e-8
    )
    put(
        "repetition",
        [
            dict(measure=k, **difference(v.to_numpy(), g, weights), overall=v.mean())
            for k, v in scores.items()
        ],
    )
    print("Late transfer and geometric references verified", len(first))


if __name__ == "__main__":
    main()
