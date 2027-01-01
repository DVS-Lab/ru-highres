"""Pre-specified check of within- and across-game choice decoding in V1/V2.

Run with the pass2, trialwise, fieldmap_pilot and pupil modules on PYTHONPATH
and single-threaded BLAS. The cache and its audited source events are read
only. The entire output directory, including fold scores, stays private.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import t
from sklearn.preprocessing import StandardScaler

from feedback import TASKS, check, read_run
from manuscript_stats import holm, tsv
from pilot import responses
from prepare import digest, js
from recovery import fixed_gls

RUNS = [(game, run) for game in TASKS for run in (1, 2)]
PAIRS = list(permutations(range(4), 2))
WITHIN = np.array([i // 2 == j // 2 for i, j in PAIRS])
DRAWS = 5000
CHANCE = 1 / 3


def verify_events(raw, rows, game, run, scan):
    """Verify trial identity and choice timing against the audited BIDS run."""
    hit = pd.DataFrame([r for r in raw if r["deck"] is not None])
    check(
        len(raw) == 40
        and len(hit) == len(rows)
        and rows.task.eq(game).all()
        and rows.run.eq(run).all()
        and rows.scan.eq(scan).all()
        and rows.deck.isin([1, 2, 3]).all()
        and np.array_equal(hit.outcome.to_numpy(str), rows.outcome.to_numpy(str)),
        "Unexpected run or event sequence",
    )
    fields = [
        "trial",
        "deck",
        "rt",
        "choice_onset",
        "choice_duration",
        "onset",
        "duration",
    ]
    check(
        np.allclose(hit[fields], rows[fields], rtol=0, atol=1e-7),
        "Choice or feedback mismatch",
    )
    check(
        rows.rt.between(0.75, 3.25).all()
        and (rows.choice_onset + rows.rt < rows.onset).all()
        and (np.diff(rows.trial) > 0).all()
        and (np.diff(rows.choice_onset) > 0).all(),
        "Choice frame timing or order",
    )


def frame_onsets(log, rows):
    """Recover the choice clock independently of the BIDS response_time label."""
    events = pd.DataFrame(loadmat(log, simplify_cells=True)["data"])
    hits = events.loc[events.lapse == 0]
    check(
        len(events) == 40
        and all(np.array_equal(order, [1, 2, 3]) for order in events.deckorder)
        and np.array_equal(hits.index + 1, rows.trial)
        and np.array_equal(hits.deckchoice, rows.deck),
        "Scanner trial or deck order",
    )
    # The archived response_time and duration BOTH include the 750 ms
    # selection frame. Use the button latency from the scanner, not the
    # end of that frame. Choice and feedback event files use rounded seconds.
    latency = hits.RT.to_numpy()
    for actual, expected in [
        (hits.decisionphase_onset, rows.choice_onset),
        (hits.feedback_onset, rows.onset),
        (latency + 0.75, rows.rt),
        (latency + 0.75, rows.choice_duration),
    ]:
        check(
            np.allclose(actual, expected, atol=1e-6, rtol=0), "Scanner clock mismatch"
        )
    onset = hits.decisionphase_onset.to_numpy() + latency
    check(
        np.allclose(onset, hits.RT_onset, atol=0.05, rtol=0),
        "Check logged response timestamp",
    )
    return onset


def choice_design(rows, start, x, onset):
    """Append single-choice regressors to the full original nuisance design."""
    n = len(rows)
    check(0 <= start < 2 and len(x) == 326, "Unexpected acquisition clock")
    time = 2.0 * np.arange(len(x)) + start
    fb = responses(time, rows.onset, rows.duration)
    pooled = responses(time, rows.choice_onset, rows.choice_duration).sum(1)
    np.testing.assert_allclose(x[:, :n], fb - fb.mean(0), atol=1e-6)
    np.testing.assert_allclose(
        x[:, n], (pooled - pooled.mean()) / pooled.std(), atol=1e-6
    )
    frames = responses(time, onset, 0.75)
    # Put the choice columns first so the first n fitted coefficients are the maps.
    design = np.column_stack([frames - frames.mean(0), x])
    check(
        np.linalg.matrix_rank(np.column_stack([design, np.ones(len(x))]))
        == design.shape[1] + 1,
        "Rank-deficient choice design",
    )
    return design


def choice_maps(design, y, n):
    check(len(y) == len(design) and np.isfinite(y).all(), "Unexpected time series")
    op, _, rho, _, _ = fixed_gls(design, y)
    beta = op[:n] @ y
    check(np.isfinite(beta).all(), "Invalid choice coefficients")
    return beta - beta.mean(1, keepdims=True), rho


def load_person(job):
    """Read the exact screened cache and check events without matching by row count alone."""
    root, person, behavior = job
    folder = root / "cache" / person
    meta = {r["key"]: r for r in js(folder / "done.json")}
    sources = js(folder / "sources.json")
    with np.load(folder / "regions.npz") as atlas:
        mask = atlas["V1V2"]
    check(mask.dtype == bool and mask.ndim == 1 and mask.sum() > 1, "Visual support")
    patterns, labels, audit = [], [], []
    for game, run in RUNS:
        key = f"{game}_{run}"
        m = meta[key]
        rows = tsv(folder / (key + ".tsv"))
        stem = f"{person}_task-{game}_run-{run:02}"
        [bold] = [Path(p) for p in sources if Path(p).name == stem + "_bold.json"]
        check(digest(bold) == sources[str(bold)], "Source metadata changed")
        raw = read_run(bold.with_name(stem + "_events.tsv"), game, run)
        verify_events(raw, rows, game, run, m["scan"])
        check(
            m["task"] == game
            and m["n"] == len(rows)
            and m["TR"] == 2
            and m["df6"] - m["df24"] == 18,
            "Run metadata mismatch",
        )
        with np.load(folder / (key + "_fit.npz")) as fit:
            x = fit["x"]
            y = fit["y"][:, mask].astype(float)
        # 24 motion, displacement, six aCompCor, drift, spikes, nonsteady and decision terms.
        extra = 24 + 1 + 6 + m["cosines"] + m["spikes"] + m["nonsteady"]
        check(x.shape[1] == len(rows) + 1 + (len(rows) < 40) + extra, "Nuisance count")
        code = person.removeprefix("sub-")
        log = behavior / code / f"{code}_{game[:3]}feedback_{m['scan']}.mat"
        onset = frame_onsets(log, rows)
        design = choice_design(rows, m["start"], x, onset)
        pattern, rho = choice_maps(design, y, len(rows))
        deck = rows.deck.to_numpy(int) - 1
        labels.append(deck)
        patterns.append(pattern)
        audit.append(
            dict(
                game=game,
                run=run,
                scan=m["scan"],
                trials=len(deck),
                voxels=int(mask.sum()),
                smallest_class=int(np.bincount(deck, minlength=3).min()),
                ar=rho,
                residual_df=len(x) - design.shape[1] - 1,
            )
        )
    check(
        [a["scan"] for a in audit] in ([1, 3, 2, 4], [2, 4, 1, 3]),
        "Nonalternating or mislabeled games",
    )
    return patterns, labels, audit


def permute(deck, index, run, draws):
    """One independently permuted row per draw, shared across all uses of the run."""
    rng = np.random.default_rng([261231, index, run])
    labels = np.tile(deck, (draws + 1, 1))
    labels[1:] = rng.permuted(labels[1:], axis=1)
    return labels


def ridge_operator(train, tests):
    """Linear ridge in trial space, with voxel scaling learned from the training run."""
    scaler = StandardScaler().fit(train)
    a = scaler.transform(train)
    b = scaler.transform(tests)
    v = a.shape[1]
    return np.linalg.solve(a @ a.T / v + np.eye(len(a)), a @ b.T / v).T


def balanced(predicted, labels):
    """Mean recall over the three positions, separately for each permutation."""
    return np.mean(
        [
            ((predicted == k) & (labels == k)).sum(axis=1) / (labels == k).sum(axis=1)
            for k in range(3)
        ],
        axis=0,
    )


def decode(patterns, labels, index, draws=DRAWS):
    """Use one ridge solve per training run, reusing it for all folds and permutations."""
    eligible = [
        k for k, y in enumerate(labels) if np.array_equal(np.unique(y), np.arange(3))
    ]
    shuffled = {k: permute(labels[k], index, k, draws) for k in eligible}
    scores = np.full((len(PAIRS), 1 + draws), np.nan)
    for i in eligible:
        held = [j for j in eligible if j != i]
        if not held:
            continue
        tests = np.concatenate([patterns[j] for j in held])
        weights = ridge_operator(patterns[i], tests)
        target = np.eye(3)[shuffled[i]]
        target -= target.mean(1, keepdims=True)
        start = 0
        for j in held:
            stop = start + len(labels[j])
            pred = (weights[start:stop] @ target).argmax(axis=-1)
            scores[PAIRS.index((i, j))] = balanced(pred, shuffled[j])
            start = stop
    return scores


def summarize(scores):
    """Each contributor has weight one after averaging eligible pairs, also under the null."""
    valid = np.isfinite(scores[:, :, 0])
    check(np.array_equal(np.isfinite(scores).all(2), valid), "Incomplete null")
    output = []
    for comparison, use in (("within", WITHIN), ("across", ~WITHIN)):
        counts = valid[:, use].sum(1)
        people = counts > 0
        n = int(people.sum())
        check(n >= 2, "Insufficient eligible participants")
        means = np.nansum(scores[people][:, use], axis=1) / counts[people, None]
        observed = means[:, 0]
        mean = observed.mean()
        error = t.ppf(0.975, n - 1) * observed.std(ddof=1) / np.sqrt(n)
        null = means[:, 1:].mean(0)
        # Include ties, allowing for last-bit changes in the order of summation.
        exceed = int((null >= mean - 1e-14).sum())
        output.append(
            dict(
                comparison=comparison,
                n=n,
                excluded_people=len(scores) - n,
                directed_pairs=int(counts.sum()),
                lost_pairs=int(counts.size * use.sum() - counts.sum()),
                mean=mean,
                low=mean - error,
                high=mean + error,
                chance=CHANCE,
                draws=len(null),
                null_mean=null.mean(),
                exceed=exceed,
                p=(1 + exceed) / (1 + len(null)),
            )
        )
    result = pd.DataFrame(output)
    result["holm2"] = holm(result.p.to_numpy())
    result["success"] = (result["mean"] > CHANCE) & (result.holm2 < 0.05)
    return result


def verify_census(cache, ids, audit):
    """Match trial counts and physical order to the frozen metadata run by run."""
    expected = []
    for i, person in enumerate(ids):
        meta = {r["key"]: r for r in js(cache / "cache" / person / "done.json")}
        for game, run in RUNS:
            source = meta[f"{game}_{run}"]
            expected.append((i, game, run, source["scan"], source["n"]))
    fields = ["index", "game", "run", "scan", "trials"]
    actual = list(audit[fields].itertuples(index=False, name=None))
    check(actual == expected, "Screened trial census or task order")


def main(cache, output, behavior, workers):
    ids = js(cache / "groups.json")["screen19"]
    check(len(ids) == len(set(ids)) == 19, "Screened roster")
    output.mkdir(mode=0o700)
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(load_person, [(cache, s, behavior) for s in ids]))
        audit = pd.DataFrame(
            [dict(index=i, **r) for i, (_, _, rows) in enumerate(data) for r in rows]
        )
        audit.to_csv(output / "audit.tsv", sep="\t", index=False)
        verify_census(cache, ids, audit)
        print("Run, event, design and trial checks passed", flush=True)
        jobs = [pool.submit(decode, x, y, i) for i, (x, y, _) in enumerate(data)]
        scores = np.stack([job.result() for job in jobs])
    np.savez_compressed(output / "private_folds.npz", scores=scores, pairs=PAIRS)
    group = summarize(scores)
    group.to_csv(output / "aggregate.tsv", sep="\t", index=False)
    print(group.to_string(index=False), flush=True)
    if not group.success.any():
        raise SystemExit(
            "STOP: review run alignment, event timing and label order before finalizing"
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--behavior", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    main(args.cache, args.output, args.behavior, args.workers)
