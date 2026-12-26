"""Validate legacy folds before evaluating new source contrasts and frozen transfer."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from value_ridge import (
    select,
    train,
    held,
    rotations,
    performance,
    common_maps,
)
from value_data import OUT, W, CARD, SEED, save
from value_targets import convert, targets
from cohorts import groups
from study import KEYS
from feedback import check
from manuscript_stats import tsv
from decode_card import features


def subset(pair, mask):
    d, x = pair
    return d.loc[mask], x[mask]


def split(runs, model):
    return [subset(pair, select(pair[0], model)) for pair in runs]


def matched(runs, rng):
    bank = []
    for d, x in runs:
        choices = [np.flatnonzero(d.outcome == v) for v in (1, 2, 3)]
        k = min(map(len, choices))
        use = np.sort(
            np.concatenate([rng.choice(v, k, replace=False) for v in choices])
        )
        bank.append((d.iloc[use], x[use]))
    return bank


def read(s):
    f = W / "cache" / s
    grid = np.load(f / "regions.npz")
    tab = tsv(OUT / "cards.tsv")
    raw = []
    for i in (1, 2):
        d = tab[(tab.subject == s) & (tab.run == i)].reset_index(drop=True)
        with np.load(CARD / "people" / s / f"card_{i}.npz") as b:
            shared = b["shared"]
            raw.append((d, b["maps"]))
    frame = tsv(CARD / "trials.tsv")
    tests = {}
    for t, i in KEYS:
        d = frame[
            (frame.subject == s) & (frame.task == t) & (frame.run == i)
        ].reset_index(drop=True)
        tests[t, i] = d, np.load(f / f"{t}_{i}_24.npy")[:, shared]
    return raw, tests, {roi: grid[roi][shared] for roi in ("ventral", "dorsal", "V1V2")}


def score_tests(base, tests, b, draws, extra):
    results = []
    for (t, i), (d, x) in tests.items():
        z = x @ b
        for k in targets(t):
            row = dict(
                **base,
                task=t,
                run=i,
                target=k,
                adjusted=float(convert(d, k, z)),
                raw=float(convert(d, k, z, "raw")),
            )
            if extra:
                low = d.fd <= 0.5
                row["lowfd"] = float(convert(d.loc[low], k, z[low.to_numpy()]))
                if k in ("points", "U", "S"):
                    vals = [convert(d.iloc[j], k, z[j]) for j in draws[t, i]]
                    row["matched"] = np.mean(vals)
                if k == "S":
                    row["net_count"] = float(convert(d, k, z, "adjusted_count"))
            if np.ndim(row["adjusted"]):
                raise ValueError("Scalar required")
            results.append(row)
    return results


def person(job):
    j, s, legacy = job
    raw, tests, masks = read(s)
    rng = np.random.default_rng(SEED + j)
    n = min(len(d) for d, x in tests.values())
    draws = {
        k: [np.sort(rng.choice(len(d), n, replace=False)) for _ in range(128)]
        for k, (d, x) in tests.items()
    }
    validations = []
    rows = []
    stability = []
    rotation = []
    failures = []
    models = ["legacy"] if legacy else ["GN", "NL", "GL", "salience"]
    for roi, mask in masks.items():
        vs = roi == "ventral"
        for kind in (
            ["pattern", "mean", "blocks", "nuisance", "nuisance_blocks"]
            if vs
            else ["pattern", "mean"]
        ):
            if legacy and (not vs or kind == "nuisance_blocks"):
                continue
            nuisance = kind.startswith("nuisance")
            runs = [
                (d, features(x[:, mask], "nuisance" if nuisance else kind, d))
                for d, x in raw
            ]
            dest = (
                {}
                if nuisance
                else {
                    (t, i): (d, features(x[:, mask], kind, d))
                    for (t, i), (d, x) in tests.items()
                }
            )
            base = dict(subject=s, roi=roi, kind=kind)
            weights = {}
            for model in models:
                tag = dict(**base, model=model)
                src = split(runs, model)
                for a, c in ((0, 1), (1, 0)):
                    d, x = src[c]
                    row = dict(**tag, train=a + 1, ntrain=len(src[a][0]), ntest=len(d))
                    for k in [1, 2, 3]:
                        row[f"n{k}"] = sum(d.outcome == k)
                    try:
                        z = held(
                            src[a], src[c], model, nuisance, kind.endswith("blocks")
                        )
                        row.update(performance(d.outcome.to_numpy(), z, model))
                        if vs and kind == "pattern" and not legacy:
                            rotation.append(rotations(src[a], src[c], model, rng))
                    except ValueError as exc:
                        failures.append(dict(**row, reason=str(exc)))
                    validations.append(row)
                if nuisance or kind == "blocks":
                    continue
                for label, subset_runs in [
                    ("both", src),
                    ("first", src[:1]),
                    ("second", src[1:]),
                ]:
                    b = train(subset_runs, model)[0]
                    weights[model, label] = b
                    rows.extend(
                        score_tests(
                            dict(**tag, source=label),
                            dest,
                            b,
                            draws,
                            vs and kind == "pattern" and label == "both" and not legacy,
                        )
                    )
                if kind == "pattern":
                    stability.append(
                        dict(
                            **tag,
                            metric="run_map",
                            r=np.corrcoef(
                                weights[model, "first"], weights[model, "second"]
                            )[0, 1],
                        )
                    )
            if legacy or not vs or kind != "pattern":
                continue
            maps = common_maps(runs)
            for label, b in maps.items():
                weights[label, "both"] = b
                rows.extend(
                    score_tests(
                        dict(**base, model=label, source="both"), dest, b, draws, False
                    )
                )
            for left, r in combinations(models + list(maps), 2):
                stability.append(
                    dict(
                        **base,
                        model=left + "_" + r,
                        metric="weight_alignment",
                        r=np.corrcoef(weights[left, "both"], weights[r, "both"])[0, 1],
                    )
                )
            # Same draws of each class across all three pairwise comparisons.
            samples = [matched(runs, rng) for _ in range(128)]
            for model in models:
                tag = dict(**base, model=model)
                for label, cond in [
                    ("high", lambda d: d.ishigh == 1),
                    ("low", lambda d: d.ishigh == 0),
                    ("nonoverlap", lambda d: d.digit >= 5),
                ]:
                    use = [subset(pair, cond(pair[0])) for pair in runs]
                    try:
                        b = train(use, model)[0]
                    except ValueError as exc:
                        failures.append(dict(**tag, source=label, reason=str(exc)))
                        b = np.full(mask.sum(), np.nan)
                    rows.extend(
                        score_tests(dict(**tag, source=label), dest, b, draws, False)
                    )
                if model == "salience":
                    continue
                coefs = np.stack([train(samp, model)[0] for samp in samples], axis=1)
                for (t, i), (d, x) in dest.items():
                    for k in targets(t):
                        rows.append(
                            dict(
                                **tag,
                                source="equal",
                                task=t,
                                run=i,
                                target=k,
                                adjusted=np.mean(convert(d, k, x @ coefs)),
                            )
                        )
    return validations, rows, stability, rotation, failures


def verify(v, d):
    x = tsv(CARD / "folds.tsv").query("roi=='ventral'")
    left = x.rename(columns={"model": "kind", "source": "train"})
    keys = ["subject", "kind", "train"]

    def compare(a, b, keys, cols):
        a = a.set_index(keys, verify_integrity=True).sort_index()
        b = b.set_index(keys, verify_integrity=True).sort_index()
        check(a.index.equals(b.index), "Legacy alignment")
        np.testing.assert_allclose(a[cols], b[cols], atol=1e-7)

    compare(left, v, keys, ["auc", "separation"])
    old = (
        tsv(CARD / "scores.tsv")
        .query("roi=='ventral'")
        .rename(columns={"model": "kind"})
    )
    names = dict(
        points="points", shift_pp="U", surprise_bits="S", programmed="P", p_prior="Q"
    )
    old["target"] = old.target.map(names)
    old["source"] = old.source.replace({"pooled": "both"})
    compare(
        old,
        d[d.target.isin(names.values())],
        ["subject", "kind", "source", "task", "run", "target"],
        ["adjusted", "raw"],
    )
    print("Matched GL", len(v), len(old))


def main(legacy):
    if not legacy:
        for stage in ("check_value", "legacy", "design_support", "value_recovery"):
            check(
                (OUT / (stage + ".exit")).read_text().strip() == "0",
                "Missing gate: " + stage,
            )
    with ProcessPoolExecutor(5) as pool:
        v, r, w, rot, bad = zip(
            *pool.map(
                person, [(j, s, legacy) for j, s in enumerate(groups()["paired"])]
            )
        )
    dv, dr = pd.DataFrame(sum(v, [])), pd.DataFrame(sum(r, []))
    if legacy:
        verify(dv, dr)
    else:
        check((OUT / "legacy.exit").read_text().strip() == "0", "Unverified GL")
        np.save(OUT / "offsets.npy", np.asarray(rot))
    prefix = "old_" if legacy else ""
    save(prefix + "source", dv)
    save(prefix + "scores", dr)
    save(prefix + "stability", sum(w, []))
    if any(bad):
        save(prefix + "unavailable", sum(bad, []))
    print("Completed", len(dv), len(dr), len(sum(bad, [])))


if __name__ == "__main__":
    main("--legacy" in sys.argv)
