"""Independent monetary localizer; selection never sees main-task responses."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from cohorts import frame, groups, stats
from feedback import check
from glm_card import centered, zscore, fit
from manuscript_stats import holm, tsv
from pilot import responses
from prepare import js
from regional_slopes import controls, indicators, slopes
from study import A, KEYS, REGS, put, roots

VS = "ventral"
DRAWS = 2000


def top(scores):
    x = np.asarray(scores)
    check(
        x.ndim == 1 and len(x) > 2 and np.isfinite(x).all(), "Invalid monetary scores"
    )
    k = (len(x) + 2) // 3
    index = np.argsort(-x, kind="stable")[:k]
    return np.isin(np.arange(len(x)), index)


def design(d, x, start, choice):
    t = 2 * np.arange(len(x)) + start
    fb = x[:, : len(d)]
    np.testing.assert_allclose(
        fb, centered(responses(t, d.onset, d.duration)), atol=1e-6
    )
    dec = responses(t, d.choice_onset, d.choice_duration)
    nuisance = np.column_stack([x[:, len(d) :], zscore(dec @ indicators(choice))])
    return fb, nuisance


def signed_fit(matrix, y):
    b, _, _, op = fit(matrix, y.mean(1).astype(float))
    return b[2] - b[0], op[2] - op[0]


def monetary(d, x, start, y, masks):
    fb, nuisance = design(d, x, start, d.ishigh)
    check(
        set(d.outcome) == {1, 2, 3}
        and d.trial.is_monotonic_increasing
        and d.trial.is_unique,
        "Outcome levels",
    )
    by_outcome = fb @ np.eye(3)[d.outcome.to_numpy(int) - 1]
    pos = d.trial.to_numpy() / 45
    simple = np.column_stack([by_outcome, nuisance])
    adjusted = np.column_stack([simple, fb @ centered(np.column_stack([pos, pos**2]))])
    previous = {}
    effects = {}
    for name, m in masks.items():
        previous[name] = signed_fit(simple, y[:, m])[0]
        effects[name], op = signed_fit(adjusted, y[:, m])
        if name == VS:
            # Common run-specific whitening, so the map mean must recover the ROI contrast.
            scores = op @ y[:, m]
            np.testing.assert_allclose(scores.mean(), effects[name], atol=2e-6)
    return previous, effects, scores, adjusted


def localize(s, grid):
    _, _, g, _ = roots()
    cache = Path(os.environ["CARD"]) / "people" / s
    records = []
    maps = []
    runs = []
    for j in (1, 2):
        k = f"card_{j}"
        d = tsv(g / "film24" / s / (k + ".feat") / "trials.tsv")
        with np.load(cache / (k + ".npz")) as b:
            shared = b["shared"]
            check(
                shared.dtype == bool and not np.any(grid[VS] & ~shared),
                "Anatomical support mismatch",
            )
            if j == 1:
                support = shared
            else:
                np.testing.assert_array_equal(support, shared)
            masks = {r: grid[r][shared] for r in REGS}
            y = b["y"]
            check(y.shape[1] == shared.sum(), "Support mismatch")
            prior, adjusted, score, matrix = monetary(
                d, b["x"], b["start"].item(), y, masks
            )
            maps.append(score)
            runs.append((matrix, y[:, masks[VS]]))
            for roi in REGS:
                records.append(
                    dict(
                        subject=s,
                        run=j,
                        roi=roi,
                        prior=prior[roi],
                        adjusted=adjusted[roi],
                    )
                )
    sel = top(np.mean(maps, axis=0))
    m1, m2 = map(top, maps)
    info = dict(
        subject=s,
        voxels=len(sel),
        selected=int(sel.sum()),
        spatial_r=np.corrcoef(maps)[0, 1],
        overlap=(m1 & m2).sum() / sel.sum(),
        chance=sel.mean(),
        excess=((m1 & m2).sum() / sel.sum()) - sel.mean(),
    )
    # Evaluate selected CardGame voxels only on the other run.
    for i, train in enumerate([m1, m2]):
        mat, signal = runs[1 - i]
        held = signed_fit(mat, signal[:, train])[0]
        info[f"train{i + 1}"] = held - maps[1 - i].mean()
        info[f"held{i + 1}"] = held
    info["validation"] = (info["train1"] + info["train2"]) / 2
    info["held"] = (info["held1"] + info["held2"]) / 2
    return sel, records, info


def size_check(voxel, sel, index):
    # Same subset for both main tasks within each draw, no resampling of people.
    rng = np.random.default_rng([261243, index])
    k = int(sel.sum())
    diffs = voxel - voxel.mean(axis=0)
    subsets = np.argpartition(rng.random((DRAWS, len(sel))), k - 1, axis=1)[:, :k]
    return np.vstack([diffs[sel].mean(0), diffs[subsets].mean(1)])


def person(job):
    i, s = job
    o, w, *_ = roots()
    f = w / "cache" / s
    grid = np.load(f / "regions.npz")
    selected, money, stability = localize(s, grid)
    np.save(o / (s + "_mask.npy"), selected)
    raw = []
    voxel = []
    meta = {r["key"]: r for r in js(f / "done.json")}
    masks = {
        "anatomical": np.ones_like(selected),
        "localized": selected,
        "remaining": ~selected,
    }
    for task, j in KEYS:
        k = f"{task}_{j}"
        d = frame(f, task, j)
        with np.load(f / (k + "_fit.npz")) as src:
            x = src["x"]
            y = src["y"][:, grid[VS]]
        maps = np.load(f / (k + "_24.npy"), mmap_mode="r")[:, grid[VS]]
        fb, nuisance = design(d, x, meta[k]["start"], d.deck)
        c = controls(d, task)
        target = "points" if task == A else "expectedness"
        v = d.points if task == A else -d.surprise_bits
        for name, mask in masks.items():
            signal = y[:, mask].mean(1).astype(float)
            trial = maps[:, mask].mean(1)
            row = slopes(fb, nuisance, c, signal, trial, v)
            level = fit(np.column_stack([fb.sum(1), nuisance, fb @ c]), signal)[0][0]
            raw.append(
                dict(
                    subject=s,
                    task=task,
                    run=j,
                    target=target,
                    mask=name,
                    level=level,
                    ar=row["ar"],
                    film=row["film"],
                )
            )
            if name == "anatomical":
                z = zscore(v.to_numpy(float))
                matrix = np.column_stack([fb.sum(1), fb @ z, nuisance, fb @ c])
                coef = fit(matrix, signal)[3][1] @ y
                np.testing.assert_allclose(coef.mean(), row["ar"], atol=2e-6)
                voxel.append(coef)
    check([j for t, j in KEYS] == [1, 2, 1, 2] and KEYS[0][0] == A, "Target ordering")
    ref = np.stack(voxel).reshape(2, 2, -1).mean(1).T
    return money, stability, raw, size_check(ref, selected, i)


def validate(o, card, slopes_table):
    ref = tsv(Path(os.environ["CARD"]) / "betas.tsv")
    m = ref[(ref.task == "card") & (ref.term == "gain-loss")]
    k = ["subject", "run", "roi"]
    np.testing.assert_allclose(
        card.set_index(k).prior.sort_index(),
        m.set_index(k).value.sort_index(),
        atol=2e-6,
    )
    folder = Path(os.environ["PRIOR"])
    ids = slopes_table.subject.unique()
    k = ["subject", "task", "run"]
    observed = (
        slopes_table[slopes_table["mask"] == "anatomical"].set_index(k).sort_index()
    )
    for file, terms in [("slopes", ["ar", "film"]), ("cells", ["mean"])]:
        a = tsv(folder / (file + ".tsv"))
        use = (a.spec == "adjusted") & (a.roi == VS) & a.subject.isin(ids)
        if file == "slopes":
            use &= a.target.isin(["points", "expectedness"])
        b = a[use].set_index(k).sort_index()
        pd.testing.assert_index_equal(observed.index, b.index)
        for term in terms:
            np.testing.assert_allclose(
                observed["level" if term == "mean" else term], b[term], atol=2e-6
            )
    print("Verified source and A1 rows", len(card), len(observed), flush=True)
    for name, d in [("monetary", card), ("main", slopes_table)]:
        d.to_csv(o / (name + ".tsv"), mode="x", index=False, sep="\t")


def source_summary(card, quality):
    v = card.groupby(["subject", "roi"]).adjusted.mean().unstack()
    rows = [dict(region=r, **stats(v[r], flip=True)) for r in REGS]
    tests = [
        dict(region="VS_minus_" + r, **stats(v[VS] - v[r], flip=True)) for r in REGS[1:]
    ]
    for row, p in zip(tests, holm(np.array([r["p"] for r in tests])), strict=True):
        row["holm4"] = p
    put("money", rows + tests)
    diag = []
    for k, a in quality.drop(columns="subject").items():
        row = dict(metric=k, minimum=a.min(), maximum=a.max(), median=a.median())
        if k in ["selected", "voxels", "chance", "overlap"]:
            row.update(mean=a.mean(), n=len(a))
        else:
            row.update(stats(a, flip=True))
        diag.append(row)
    put("reliability", diag)


def comparisons(d):
    rows = []
    for method in ["ar", "film", "level"]:
        grid = d.pivot(
            index=["subject", "run"], columns=["mask", "target"], values=method
        )
        check(grid.shape == (34, 6) and grid.notna().all().all(), "Main pair support")
        for mask, z in [
            ("anatomical", grid.anatomical),
            ("localized", grid.localized),
            ("remaining", grid.remaining),
            ("gain", grid.localized - grid.anatomical),
            ("vs_remaining", grid.localized - grid.remaining),
        ]:
            for tag, a in [
                ("both", z.groupby("subject").mean()),
                ("first", z.xs(1, level="run")),
                ("second", z.xs(2, level="run")),
            ]:
                tests = []
                for target, y in [
                    ("points", a.points),
                    ("expectedness", a.expectedness),
                    ("average", (a.points + a.expectedness) / 2),
                    ("difference", a.points - a.expectedness),
                ]:
                    tests.append(
                        dict(
                            method=method,
                            mask=mask,
                            run=tag,
                            target=target,
                            **stats(y, flip=True),
                        )
                    )
                if tag == "both" and mask == "gain" and method == "ar":
                    for row, p in zip(
                        tests[:2],
                        holm(np.array([r["p"] for r in tests[:2]])),
                        strict=True,
                    ):
                        row["holm2"] = p
                rows.extend(tests)
    put("comparison", rows)


def random_summary(data):
    rows = []
    for target, values in [
        ("points", data[:, :, 0]),
        ("expectedness", data[:, :, 1]),
        ("average", data.mean(2)),
    ]:
        null = values[:, 1:].mean(0)
        a = values[:, 0]
        rows.append(
            dict(
                target=target,
                **stats(a, flip=True),
                draws=len(null),
                random_mean=null.mean(),
                random_low=np.quantile(null, 0.025),
                random_high=np.quantile(null, 0.975),
                fraction_greater_equal=np.mean(null >= a.mean()),
            )
        )
    put("random", rows)


def main():
    o, *_ = roots()
    ids = groups()["paired"]
    with ProcessPoolExecutor(17) as pool:
        m, s, r, check_draws = zip(*pool.map(person, enumerate(ids)), strict=True)
    card = pd.DataFrame(sum(m, []))
    data = pd.DataFrame(sum(r, []))
    quality = pd.DataFrame(s)
    validate(o, card, data)
    np.testing.assert_allclose(
        quality.validation,
        quality.held
        - card[card.roi == VS].groupby("subject").adjusted.mean().loc[ids].values,
        atol=2e-6,
    )
    quality.to_csv(o / "quality.tsv", index=False, sep="\t", mode="x")
    source_summary(card, quality)
    comparisons(data)
    random_summary(np.stack(check_draws))
    print("Complete", len(ids), flush=True)


if __name__ == "__main__":
    main()
