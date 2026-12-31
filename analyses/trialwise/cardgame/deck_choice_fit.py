"""Three-option softmax prediction, with deletion refits for shared training sets."""

from itertools import combinations
import numpy as np
from scipy.special import softmax, log_softmax
from deck_data import jackknife
from feedback import check
from prospective import center, maxima


def fit(x, y, penalty=1.0):
    """Ridge on training-set SD units, as in deck_learning. Newton with line search."""
    scale = x.std((0, 1))
    design = x / np.where(scale > 1e-9, scale, 1)
    idx = np.arange(len(y)), y
    chosen = design[idx].sum(0)
    b = np.zeros(design.shape[-1])
    h = penalty * np.eye(len(b))

    def loss(v):
        return -log_softmax(design @ v, axis=1)[idx].sum() + penalty * (v @ v) / 2

    for _ in range(50):
        p = softmax(design @ b, axis=1)
        mu = np.einsum("nd,ndf->nf", p, design)
        grad = mu.sum(0) - chosen + penalty * b
        flat = design.reshape(-1, len(b))
        info = flat.T @ (flat * p.reshape(-1, 1)) - mu.T @ mu + h
        step = np.linalg.solve(info, grad)
        if grad @ step < 1e-12:
            break
        rate = 1.0
        initial = loss(b)
        while loss(b - rate * step) > initial - 1e-4 * rate * (grad @ step):
            rate *= 0.5
            check(rate > 1e-9, "Line search failed")
        b -= rate * step
    else:
        raise ValueError("Deck choice fit did not converge")
    return b, b / np.where(scale > 1e-9, scale, 1)


def design(data, base, *terms):
    return np.concatenate(
        [data[base], *[center(data[key])[:, :, None] for key in terms]], axis=2
    )


def deletion_scores(xs, ys, tops, conflicts, extras=()):
    """Each double deletion supplies two different validation folds."""
    n = len(xs)
    x, y = np.concatenate(xs), np.concatenate(ys)
    ids = np.repeat(np.arange(n), list(map(len, ys)))
    # Index 0 uses all participants; index i+1 omits i before doing CV.
    scores = np.full((n + 1, n, 3 + len(extras)), np.nan)
    coefs = []
    for omit in [(), *((i,) for i in range(n)), *combinations(range(n), 2)]:
        keep = ~np.isin(ids, omit)
        b, raw = fit(x[keep], y[keep])
        if len(omit) < 2:
            coefs.append(b[-1])
        for i in omit:
            j = 0 if len(omit) == 1 else sum(omit) - i + 1
            lp = log_softmax(xs[i] @ raw, axis=1)
            unique = tops[i].sum(1) == 1
            expected = (np.exp(lp) * tops[i]).sum(1)
            scores[j, i, :3] = (
                lp[np.arange(len(lp)), ys[i]].mean() / np.log(2),
                expected[unique].mean(),
                expected[conflicts[i]].mean(),
            )
            for col, choices in enumerate(extras, 3):
                a = choices[i]
                scores[j, i, col] = (np.exp(lp) * a).sum(1)[a.sum(1) == 1].mean()
    check(np.isfinite(scores).all(-1).sum() == n * n, "Incomplete validation")
    return np.array(coefs), scores


def direct(d, v):
    idx = np.arange(len(d.y)), d.y
    out = {}
    for name in ["evsi", "eig", "entropy", "novel", "least", "quiz_bits"]:
        a = v[name]
        top = (a.max(1, keepdims=True) - a < 1e-9).astype(float)
        unique = top.sum(1) == 1
        check(unique.any(), "No uniquely best trials")
        out[name + "_top"] = top[idx][unique].mean()
        out[name + "_count"] = unique.sum()
        out[name + "_tie_credit"] = (top / top.sum(1, keepdims=True))[idx].mean()
        out[name + "_premium"] = 1.5 * center(a)[idx].mean()
    out["flat"] = np.mean(v["top"].sum(1) == 3)
    out["zero"] = np.mean(v["evsi"].max(1) < 1e-9)
    out["spread"] = np.ptp(v["evsi"], axis=1).mean()
    conflict = (v["top"].sum(1) == 1) & ((v["top"] * v["least"]).sum(1) == 0)
    check(conflict.any(), "No disagreement")
    out["conflict_top"] = v["top"][idx][conflict].mean()
    out["conflict_least"] = v["least"][idx][conflict].mean()
    out["conflict_least_chance"] = v["least"].mean(1)[conflict].mean()
    out["conflict_least_excess"] = out["conflict_least"] - out["conflict_least_chance"]
    for name, mask in [
        ("before", d.exposed.min(1) == 0),
        ("after", d.exposed.min(1) > 0),
    ]:
        out[name + "_premium"] = 1.5 * center(v["evsi"])[idx][mask].mean()
        out[name + "_n"] = mask.sum()
        adjacent = mask[1:] & (np.diff(d.slot) == 1) & (np.diff(d.run) == 0)
        out[name + "_adjacent_n"] = adjacent.sum()
        out[name + "_repeats"] = ((d.y[1:] == d.y[:-1]) & adjacent).sum()
        out[name + "_spread"] = np.ptp(v["evsi"], axis=1)[mask].mean()
    out["all"] = len(d.y)
    for key in ("eig", "evsi", "quiz_bits"):
        x = v[key]
        top = x.max(1, keepdims=True) - x < 1e-9
        unique = top.sum(1) == 1
        agree = (top * v["least"]).sum(1) > 0
        out[key + "_also_least"] = agree[unique].mean()
        out[key + "_disagree"] = (unique & ~agree).sum()
        z = center(x).ravel()
        h = v["base"].reshape(len(z), -1)
        r = z - h @ np.linalg.lstsq(h, z, rcond=1e-9)[0]
        out[key + "_var_left"] = (r @ r) / (z @ z)
    return out


def validate(ds, vs):
    ys, tops = [d.y for d in ds], [v["top"] for v in vs]
    results, people = {}, {}
    raw = [direct(d, v) for d, v in zip(ds, vs, strict=True)]
    raw_top = np.array([r["evsi_top"] for r in raw])
    conflicts = [
        (v["top"].sum(1) == 1) & ((v["top"] * v["least"]).sum(1) == 0) for v in vs
    ]
    alternatives = ["least", "quiz_bits", "eig", "novel"]
    targets = [[maxima(v[key]) for v in vs] for key in alternatives]
    for key, terms in [
        ("habit", ()),
        ("baseline", ()),
        ("evsi", ("evsi",)),
        ("top", ("top",)),
        ("eig", ("eig",)),
        ("quiz_bits", ("quiz_bits",)),
    ]:
        reference = "habit" if key == "habit" else "base"
        coefs, scores = deletion_scores(
            [design(v, reference, *terms) for v in vs],
            ys,
            tops,
            conflicts,
            targets if not terms else (),
        )
        if not terms:
            for col, name in enumerate(alternatives, 3):
                observed = np.array([r[name + "_top"] for r in raw])
                residuals = observed[None, :] - scores[:, :, col]
                results[name + "_vs_" + key] = jackknife(np.nanmean(residuals, axis=1))
                people[name + "_" + key + "_expected"] = scores[0, :, col]
            if key == "habit":
                continue
            base = scores
            residuals = raw_top[None, :] - base[:, :, 1]
            results["top_residual"] = jackknife(np.nanmean(residuals, axis=1))
            people["top_expected"] = base[0, :, 1]
            people["top_residual"] = residuals[0]
            people["base_bits"] = base[0, :, 0]
            residuals = (
                np.array([r["conflict_top"] for r in raw])[None, :] - base[:, :, 2]
            )
            results["conflict_residual"] = jackknife(np.nanmean(residuals, axis=1))
            people["conflict_expected"] = base[0, :, 2]
        else:
            delta = scores[:, :, 0] - base[:, :, 0]
            results[key + "_weight"] = jackknife(coefs)
            results[key + "_gain"] = jackknife(np.nanmean(delta, axis=1))
            people[key + "_gain"] = delta[0]
    # Challenge a ranked preference with competing rank-based heuristics.
    qtop = targets[1]
    for name, extra in [("rank", False), ("rank_quiz", True)]:
        xs = []
        for v, winner in zip(vs, qtop, strict=True):
            ranks = [maxima(v["novel"]), maxima(-v["distinct"]), maxima(v["entropy"])]
            if extra:
                ranks.append(winner)
            xs.append(
                np.concatenate([v["base"], center(np.stack(ranks, axis=2))], axis=2)
            )
        coefs, scores = deletion_scores(xs, ys, tops, conflicts, [qtop])
        if not extra:
            benchmark = scores
            for label, obs, col in [
                ("quiz_rank", [r["quiz_bits_top"] for r in raw], 3),
                ("evsi_rank", raw_top, 1),
            ]:
                residual = np.asarray(obs)[None, :] - benchmark[:, :, col]
                results[label + "_residual"] = jackknife(np.nanmean(residual, axis=1))
                people[label + "_residual"] = residual[0]
        else:
            delta = scores[:, :, 0] - benchmark[:, :, 0]
            results[name + "_weight"] = jackknife(coefs)
            results[name + "_gain"] = jackknife(np.nanmean(delta, axis=1))
            people[name + "_gain"] = delta[0]
    return results, people


def weight(xs, ys):
    x, y = np.concatenate(xs), np.concatenate(ys)
    ids = np.repeat(np.arange(len(xs)), list(map(len, ys)))
    return jackknife([fit(x[ids != j], y[ids != j])[0][-1] for j in range(-1, len(xs))])
