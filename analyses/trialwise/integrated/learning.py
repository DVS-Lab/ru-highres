"""Prospective evidence, multinomial choice, and prefix-only retention inference."""

from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, betaln, digamma, entr, logsumexp, softmax

RET = np.array([0.85, 0.95, 1.0])
PAIR = np.triu_indices(3, 1)


def deficit(n):
    return (np.sum(n, axis=-1, keepdims=True) - 3 * n) / 2


def entropy(p):
    p = np.clip(p, 0, 1)
    return (entr(p) + entr(1 - p)) / np.log(2)


def quiz(c, nodes=40):
    """Average over 12 deck-pair questions; integrate fractional beta shapes.

    Use x=sin(theta)^2 to attenuate endpoint error. The posterior probability
    changes after one observation follow the same recurrence as deck_replay.
    """
    i, j = PAIR
    other = c.sum(-1, keepdims=True) - c
    a, b, d, e = [v[..., idx, :] for idx in (i, j) for v in (c, other)]
    u, w = quadrature(nodes)
    coef = betaln(a, b) + betaln(d, e)
    k = np.exp(betaln(a + d, b + e) - coef)
    p = (
        np.exp(
            (a[..., None] - 1) * np.log(u)
            + (b[..., None] - 1) * np.log1p(-u)
            - betaln(a, b)[..., None]
        )
        * betainc(d[..., None], e[..., None], u)
        * w
    ).sum(-1)
    p = p.clip(0, 1)

    def effect(q, x, y):
        plus = (q + k / x).clip(0, 1)
        minus = (q - k / y).clip(0, 1)
        frac = x / (x + y)
        return (
            np.stack(
                [
                    f(q) - frac * f(plus) - (1 - frac) * f(minus)
                    for f in (entropy, lambda z: -100 * abs(z - 0.5))
                ],
                -1,
            ).sum(-2)
            / 12
        )

    left = effect(p, a, b)
    right = effect(1 - p, d, e)
    v = np.stack(
        [
            left[..., 0, :] + left[..., 1, :],
            right[..., 0, :] + left[..., 2, :],
            right[..., 1, :] + right[..., 2, :],
        ],
        -2,
    )
    return np.maximum(v, 0), entropy(p).mean((-1, -2))


@lru_cache(None)
def quadrature(n):
    z, w = np.polynomial.legendre.leggauss(n)
    a = (z + 1) * np.pi / 4
    return np.sin(a) ** 2, w * np.sin(2 * a) * np.pi / 4


def logfit(x, y, penalty=1.0):
    """Conditional choice-set likelihood; no choice-set intercept."""
    x = x - x.mean(1, keepdims=True)
    obs = x[np.arange(len(y)), y].sum(0)

    def loss(b):
        score = x @ b
        c = logsumexp(score, axis=1)
        grad = np.einsum("ij,ijk->k", np.exp(score - c[:, None]), x) - obs + penalty * b
        return c.sum() - obs @ b + penalty * (b @ b) / 2, grad

    opt = minimize(
        loss,
        np.zeros(x.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-12, gtol=1e-7, maxiter=350),
    )
    if not opt.success and abs(opt.jac).max() > 1e-4:
        raise ValueError("Nonconverged choice fit")
    return opt.x


def habitual(n, last, one, two, r, t, previous):
    """Local motor terms reset on a break. Cumulative counts do not."""
    a = np.broadcast_to(np.eye(3)[:, :2], (*n.shape, 2))
    repeat = one.astype(float)
    return np.concatenate(
        [
            a,
            np.stack(
                [
                    repeat,
                    two,
                    np.log1p(t - last),
                    last == 0,
                    (r - 0.5) * repeat,
                    (t / 40 - 0.5) * repeat,
                    repeat * previous[..., None],
                    deficit(n) / 5,
                ],
                -1,
            ),
        ],
        -1,
    )


def sequence(
    run,
    trial,
    info,
    choices=None,
    letters=None,
    *,
    rng=None,
    coef=None,
    mode=None,
    nodes=40,
):
    """One run pair or a batch of replays conditioned on the observed lapse slots."""
    simulate = choices is None
    m = len(coef) if simulate else 1
    idx = np.arange(m)
    if simulate:
        weights = (
            np.array([[16, 12, 8, 4], [12, 8, 4, 16], [8, 4, 16, 12]])
            if info
            else np.full((3, 4), 10)
        )
        lists = np.stack([np.repeat(np.arange(4), p) for p in weights])
        schedule = rng.permuted(np.broadcast_to(lists, (m, 2, 3, 40)), axis=-1)
    n = np.zeros((m, 3))
    evidence = np.zeros((m, 3, 3, 4))
    shots = np.zeros((m, 3, 4))
    records = []
    for step, (r, t) in enumerate(zip(run, trial)):
        if step == 0 or run[step - 1] != r:
            last = np.zeros_like(n)
            lag = np.zeros((m, 41, 3))
            prior = np.zeros(m)
        if not lag[:, t - 1].any():
            prior = np.zeros(m)
        x = habitual(n, last, lag[:, t - 1], lag[:, max(0, t - 2)], r, t, prior)
        if simulate and mode is not None:
            bits = quiz(1 + evidence[idx, mode], nodes)[0][..., 0] * 50
            x = np.concatenate([x, bits[..., None]], -1)
        if simulate:
            v = np.einsum("mjk,mk->mj", x[..., : coef.shape[1]], coef)
            y = (np.cumsum(softmax(v, axis=1), axis=1) < rng.random((m, 1))).sum(1)
            z = schedule[idx, r, y, t - 1]
        else:
            y = np.array([choices[step]])
            z = np.array([letters[step]])
        surprise = np.log2((4 + n[idx, y]) / (1 + shots[idx, y, z]))
        prior = (surprise - 2) if info else (z - 1.5)
        records.append((x, y, z, n.copy(), evidence.copy()))
        last[idx, y] = t
        lag[idx, t, y] = 1
        shots[idx, y, z] += 1
        n[idx, y] += 1
        evidence *= RET[:, None, None]
        evidence[idx, :, y, z] += 1
    x, y, z, n, c = [np.stack(b, axis=1) for b in zip(*records)]
    return x[..., :10], y, z, n, 1 + c


def retention(x, cue, y, train, people):
    """Empirical Bayes on three retention values. Share choice weights in M3.

    Profile M2 separately at each value; anchor the M3 conditional likelihood
    to the training-optimal M2 coefficients. Dirichlet(2,2,2) weights.
    """
    b0 = logfit(x[train], y[train])
    design = np.concatenate(
        [np.broadcast_to(x[:, None], (len(y), 3, 3, x.shape[-1])), cue[..., None]], -1
    )
    coef = np.stack([logfit(d[train], y[train]) for d in design.transpose(1, 0, 2, 3)])
    lps = np.log(softmax(np.einsum("nijk,ik->nij", design, coef), axis=-1).clip(1e-100))
    rows = np.arange(len(y))
    winner = np.argmax(lps[rows, :, y][train].sum(0) - 0.5 * (coef**2).sum(1))
    prob = softmax(design @ coef[winner], axis=-1)
    density = np.log(prob[rows, :, y].clip(1e-100))
    marginal = np.array(
        [density[train & (people == j)].sum(0) for j in np.unique(people[train])]
    )
    pi = np.full(3, 1 / 3)
    for _ in range(500):
        new = (1 + softmax(marginal + np.log(pi), axis=1).sum(0)) / (3 + len(marginal))
        if abs(new - pi).max() < 1e-9:
            break
        pi = new
    else:
        raise ValueError("Mixture convergence")
    return b0, coef, winner, pi, prob, density


def online(pi, density):
    log = np.r_[np.log(pi)[None], np.log(pi) + np.cumsum(density, axis=0)]
    return softmax(log, axis=1)


def forecast(x, cue, y, who, train, test):
    base, co, k, pi, p, lp = retention(x, cue, y, train, who)
    posterior = online(pi, lp[test])
    pred = np.stack(
        [
            softmax(x[test] @ base, axis=1),
            softmax(x[test] @ co[2, :-1] + co[2, -1] * cue[test, 2], axis=1),
            p[test, k],
            np.einsum("ni,nij->nj", posterior[:-1], p[test]),
        ],
        axis=1,
    )
    return pred, posterior, k, co[k, -1]


def feedback(c, y, z):
    ix = np.arange(len(y))
    a = c[ix, y, z]
    b = c[ix, y].sum(1)
    q = a / b
    return q, (digamma(a + 1) - digamma(b + 1) - np.log(q)) / np.log(2)
