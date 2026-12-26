"""Paired regional comparison of schedule and pre-outcome experience."""

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from bridge import paired
from decode_card import signflip
from deck_data import jackknife
from deck_models import predict_gain
from feedback import check
from late_models import clean, targets, REGIONS
from main_context import original
from manuscript_stats import tsv
from meaning import residual_cells, readout
from probability_history import histories, compare_ranks
from study import infer, put
from transfer import A, ICT, KEYS, centered, targets_for, folds

MODELS = {
    "P": "P",
    "Q": "Q",
    "E": "E",
    "U": "U",
    "PQ": "PQ",
    "PE": "PE",
    "PU": "PU",
    "QU": "QU",
    "EU": "EU",
    "PQU": "PQU",
    "PEU": "PEU",
}
NAMES = "PQEU"


def axes(d, q):
    tests = {k: (d[k].values, []) for k in NAMES}
    cell = residual_cells(q, d)
    np.testing.assert_allclose(cell @ d.P, np.zeros(len(d)), atol=1e-8)
    for k in "QE":
        diff = d[k] - d.P
        tests[k + "_given_P"] = (diff, [d.P])
        tests[k + "_given_PU"] = (diff, [d.P, d.U])
        tests["P_given_" + k] = (d.P, [d[k]])
        tests["P_given_" + k + "U"] = (d.P, [d[k], d.U])
        tests[k + "_given_U"] = (d[k], [d.U])
        tests[k + "_cell"] = (d[k], None)
    tests["P_given_U"] = (d.P, [d.U])
    output = []
    for name, (y, cov) in tests.items():
        proj = cell if cov is None else clean(q, cov)
        v, _ = targets(proj, [y])
        output.append((v[:, 0], proj))
        if name in ["Q_given_P", "E_given_P"]:
            np.testing.assert_allclose(
                v[:, 0], targets(proj, [d[name[0]]])[0][:, 0], atol=1e-8
            )
    return tuple(tests), (
        np.stack([v for v, p in output], axis=1),
        np.stack([p for v, p in output]),
    )


def ranks(d, name, values):
    i, j, order, rank = compare_ranks(d, name)
    record = []
    for key, subset in [("opposed", rank * order < 0), ("agree", rank * order > 0)]:
        # Signed concordance from a fixed readout; ties get half credit.
        for roi, a in values.items():
            z = np.sign(a[i] - a[j]) * rank
            record.append(
                dict(
                    target=name,
                    case=key,
                    roi=roi,
                    n=int(subset.sum()),
                    total=float(z[subset].sum()),
                )
            )
    return record


def person(folder):
    history = histories(folder)
    labs = {}
    images = {r: {} for r in REGIONS}
    diagnostics = []
    with np.load(folder / "regions.npz") as masks:
        for task, j in KEYS:
            key = task, j
            d = history[j] if task == ICT else tsv(folder / f"{A}_{j}.tsv")
            original_labs = targets_for(d, task)[0]
            if task == ICT:
                q = original_labs[1][0]
                names, labs[key] = axes(d, q)
                labels = labs[key][0]
                np.testing.assert_allclose(
                    labels[:, [0, 3]], original_labs[0][:, :2], atol=1e-8
                )
                for k in "QE":
                    a = labels[:, names.index(k)]
                    p = labels[:, 0]
                    diagnostics.append(
                        dict(
                            run=j,
                            label=k,
                            r=float(a @ p),
                            unique=1 - (a @ p) ** 2,
                            cell=np.linalg.norm(residual_cells(q, d) @ a) ** 2,
                        )
                    )
            else:
                labs[key] = original_labs
            m = np.load(folder / f"{task}_{j}_24.npy", mmap_mode="r")
            check(len(m) == len(d), "Trial alignment")
            for r, region in REGIONS.items():
                images[r][key] = centered(m[:, masks[region]])[None]
    raw = {k: folds(x, labs)[0] for k, x in images.items()}
    raw["regional"] = raw["VS"] - raw["AH"]
    records = []
    for r, f in raw.items():
        grid = paired(f)
        for spec, v in dict(
            both=f.mean(0),
            ACT=f[:4].mean(0),
            ICT=f[4:].mean(0),
            ICT1=grid[:, 0].mean(0),
            ICT2=grid[:, 1].mean(0),
            no_final=grid.reshape(4, -1)[:3].mean(0),
            final=grid[1, 1],
        ).items():
            estimates = dict(zip(names, v, strict=True))
            for k in "PQE":
                estimates[k + "_minus_U"] = estimates[k] - estimates["U"]
            for k in "QE":
                estimates[k + "_minus_P"] = estimates[k] - estimates["P"]
                np.testing.assert_allclose(
                    estimates[k + "_minus_P"],
                    estimates[k + "_minus_U"] - estimates["P_minus_U"],
                )
            records.append(dict(subject=folder.name, roi=r, group=spec, **estimates))
    grams = {}
    rank_rows = []
    for j, d in history.items():
        values = {k: readout(x, labs, j) for k, x in images.items()}
        values["regional"] = values["VS"] - values["AH"]
        for r, a in values.items():
            z = np.column_stack([labs[ICT, j][0][:, :4], a])
            grams[r, j] = z.T @ z
        for k in "QE":
            rank_rows.extend(
                dict(subject=folder.name, run=j, **v) for v in ranks(d, k, values)
            )
    return records, diagnostics, rank_rows, grams


def summarize(d, first):
    ref = tsv(Path(os.environ["BRIDGE"]) / "export/meaning.tsv")
    scores = []
    for (r, tag), f in d.groupby(["roi", "group"]):
        v = f.set_index("subject").loc[first.index].drop(columns=["roi", "group"])
        if tag in ["ACT", "ICT", "both"]:
            roi = "difference" if r == "regional" else r
            for key, name in zip(
                "PQEU",
                ["probability", "prior", "frequency", "negative_shift"],
                strict=True,
            ):
                row = ref[
                    (ref.roi == roi)
                    & (ref.train == tag)
                    & (ref.family == "ICT")
                    & (ref.target == name)
                ].iloc[0]
                np.testing.assert_allclose(
                    v[key].mean() * (-1 if key == "U" else 1), row["mean"], atol=1e-8
                )
        for k, a in v.items():
            groups = {tag: a}
            if tag == "both":
                groups.update(ACT_first=a[first], ICT_first=a[~first])
            for label, z in groups.items():
                extra = {}
                if label == "both" and k in [
                    "E_minus_P",
                    "Q_minus_P",
                    "P_minus_U",
                    "Q_minus_U",
                    "E_minus_U",
                ]:
                    extra["exact"] = signflip(z.values)
                scores.append(dict(roi=r, spec=label, target=k, **infer(z), **extra))
    put("transfer", scores)


def concordance(d, first):
    out = []
    for (k, case, r), f in d.groupby(["target", "case", "roi"]):
        for tag, v in [("both", f), ("ICT1", f[f.run == 1]), ("ICT2", f[f.run == 2])]:
            people = v.groupby("subject")[["n", "total"]].sum().loc[first.index]
            keep = people[people.n > 0]
            if tag == "both":
                check(len(keep) == len(first), "No disagreement in either run")
            a = 0.5 + 0.5 * keep.total / keep.n
            out.append(
                dict(
                    target=k,
                    case=case,
                    roi=r,
                    spec=tag,
                    pairs=keep.n.sum(),
                    minimum=keep.n.min(),
                    **infer(a, 0.5),
                    exact=signflip(a.to_numpy() - 0.5),
                )
            )
    put("concordance", out)


def evaluate(grams):
    rows = []
    comparisons = []
    reference = tsv(Path(os.environ["DECK"]) / "export/models.tsv")
    for roi in ["VS", "AH", "regional"]:
        g = np.stack([(d[roi, 1] + d[roi, 2]) / 2 for d in grams])
        scores = {}
        ids = np.arange(len(g))
        for k, variables in MODELS.items():
            cols = [NAMES.index(v) for v in variables]
            gains = [predict_gain(g[ids != i], cols) for i in range(-1, len(g))]
            scores[k] = np.array([s.sum() / v.sum() for s, v, b in gains])
            if k in ["P", "Q"]:
                name = "programmed" if k == "P" else "prior"
                region = "difference" if roi == "regional" else roi
                check_row = reference[
                    reference.spec.eq("adjusted")
                    & reference.roi.eq(region)
                    & reference.model.eq(name)
                ]
                np.testing.assert_allclose(
                    scores[k][0], check_row["mean"].item(), atol=1e-8
                )
            rows.append(dict(roi=roi, model=k, **jackknife(scores[k])))
        for k in ["Q", "E"]:
            for model, baseline in [
                (k, "P"),
                (k + "U", "PU"),
                ("P" + k, "P"),
                ("P" + k, k),
                ("P" + k + "U", "PU"),
                ("P" + k + "U", k + "U"),
            ]:
                comparisons.append(
                    dict(
                        roi=roi,
                        model=model,
                        reference=baseline,
                        **jackknife(scores[model] - scores[baseline]),
                    )
                )
    put("prediction", rows)
    put("increments", comparisons)


def main():
    w, _, first = original()
    check(len(first) == 19 and first.sum() == 11, "Roster")
    with ProcessPoolExecutor(7) as pool:
        records, diag, ranks_data, grams = zip(
            *pool.map(person, [w / "cache" / s for s in first.index]), strict=True
        )
    d = pd.DataFrame(sum(records, []))
    rank = pd.DataFrame(sum(ranks_data, []))
    o = Path(os.environ["O"])
    d.to_csv(o / "scores.tsv", index=False, sep="\t", mode="x")
    rank.to_csv(o / "ranks.tsv", index=False, sep="\t", mode="x")
    diagnostics = pd.DataFrame(sum(diag, []))
    put(
        "geometry",
        [
            dict(label=k, run=j, metric=m, **infer(f[m]))
            for (k, j), f in diagnostics.groupby(["label", "run"])
            for m in ["r", "unique", "cell"]
        ],
    )
    summarize(d, first)
    concordance(rank, first)
    evaluate(grams)
    print(
        "Transfer, ranks and held-person predictions verified", len(first), flush=True
    )


if __name__ == "__main__":
    main()
