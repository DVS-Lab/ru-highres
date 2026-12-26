"""Conditional test-side recovery using real schedules, not synthetic source validation."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cohorts import exact, groups
from manuscript_stats import tsv
from value_data import CARD, SEED
from value_targets import correlation, target, projector
from study import A, ICT, put


def simulate_run(d, k, noise, scale, signal, effect):
    p = projector(d, k)
    y = target(d, k)
    v = target(d, signal)
    v = v - v.mean()
    sd = np.std(v if scale == "raw" else p @ v)
    if sd < 1e-10:
        raise ValueError("Constant injection")
    return correlation(p, y, noise + (effect / sd) * v[:, None])


def decision(x):
    return (x.mean(0) > 0) & (np.array([exact(a) for a in x.T]) < 0.05)


def scenario(job):
    k, scale = job
    table = tsv(CARD / "trials.tsv")
    rng = np.random.default_rng(SEED)
    cases = [("null", 0)] + [
        (c, e) for c in ["equal", "points_only", "history_only"] for e in [0.10, 0.25]
    ]
    values = []
    for s in groups()["paired"]:
        d = table[table.subject == s]
        runs = []
        for game in [A, ICT]:
            pair = []
            for j in [1, 2]:
                a = d[(d.task == game) & (d.run == j)]
                pos = a.trial.values
                noise = np.linalg.cholesky(
                    0.25 ** np.abs(pos[:, None] - pos)
                ) @ rng.normal(size=(len(a), 1000))
                z = []
                for case, e in cases:
                    code = "points" if game == A else k
                    inject = "C" if case == "history_only" and game == ICT else code
                    active = (
                        case == "equal"
                        or (case == "points_only" and game == A)
                        or (case == "history_only" and game == ICT)
                    )
                    z.append(
                        simulate_run(a, code, noise, scale, inject, e if active else 0)
                    )
                pair.append(z)
            runs.append(np.mean(pair, axis=0))
        values.append(runs)
    results = []
    for (case, e), block in zip(
        cases, np.asarray(values).transpose(2, 1, 0, 3), strict=True
    ):
        a, b = block
        if not np.isfinite(block).all():
            raise ValueError("Missing simulated score")
        lead, ict, diff, rev = map(decision, [a, b, a - b, b - a])
        row = dict(
            target=k,
            scale=scale,
            scenario=case,
            effect=e,
            groups=a.shape[1],
            ACT_detect=lead.mean(),
            ICT_detect=ict.mean(),
            positive_gap=diff.mean(),
            negative_gap=rev.mean(),
            gated_positive=(lead & diff).mean(),
            ACT_only_detect=(lead & ~ict).mean(),
        )
        for key, x in [("ACT", a), ("ICT", b), ("gap", a - b)]:
            group = x.mean(0)
            row[key] = group.mean()
            row[key + "_low"], row[key + "_high"] = np.quantile(group, [0.025, 0.975])
        results.append(row)
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        put(
            "simulated_recovery",
            sum(
                pool.map(
                    scenario, [(k, m) for k in ("U", "S") for m in ("raw", "residual")]
                ),
                [],
            ),
        )
    print("Conditional recovery complete")
