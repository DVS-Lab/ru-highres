"""Optional all-available-source sensitivity, never a substitute for held-run validation."""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from feedback import check
from cohorts import groups
from prepare import digest
from value_data import G, W, CARD, OUT, estimate, save, adjust_family
from value_targets import convert
from value_ridge import train, CLASSES
from value_summary import differences
from study import A, KEYS, put
from transfer import centered
from manuscript_stats import tsv


def main():
    gap, rec = [Path(os.environ[k]) for k in ("GAP", "REC")]
    ids = groups()["paired"]
    rest = set(groups()["main"]) - set(ids)
    (solo,) = [s for s in rest if (rec / "labels" / (s + "_1.tsv")).exists()]
    (broken,) = rest - {solo}
    people = ids + [solo, broken]
    clocks = tsv(rec / "clock.tsv")
    check(
        len(clocks) == 37 and clocks.assigned.all() and clocks.residual.abs().max() < 2,
        "clock",
    )
    support = tsv(gap / "support_check.tsv")
    valid = support[support.subject == broken]
    check(
        len(valid) == 2 and valid.rate.max() <= 0.2 and valid.ventral.min() >= 0.5,
        "coverage",
    )
    ref = tsv(gap / "export/cohorts.tsv")
    old = tsv(OUT / "scores.tsv")
    old = old[(old.roi == "ventral") & (old.kind == "pattern") & (old.source == "both")]
    rows = []
    reports = []
    files = {gap / "support_check.tsv", rec / "clock.tsv", gap / "export/cohorts.tsv"}
    table = tsv(CARD / "trials.tsv")
    for method, folder, clock in [
        ("film", "estimates", "film"),
        ("adjacent", "estimates", "nominal"),
        ("reml", "restricted", "nominal"),
    ]:
        for s in people:
            if method == "film" and s == broken:
                continue
            f = W / "cache" / s
            mask = np.load(f / "regions.npz")["ventral"].copy()
            data = []
            for i in [1] if s == solo else [1, 2]:
                path = (
                    gap / "jobs" / s / f"labels{i}.tsv"
                    if s == broken
                    else (rec if s == solo else G) / "labels" / f"{s}_{i}.tsv"
                )
                d = tsv(path).dropna(subset=["outcome"]).reset_index(drop=True)
                label = (
                    "film"
                    if method == "film"
                    else ("replay_nominal" if s == broken else "full_nominal")
                )
                cache = gap / folder / s / f"{label}{i}.npz"
                files.update([path, cache])
                with np.load(cache) as a:
                    mask &= a["ok"]
                    check(
                        len(d) == len(a["maps"])
                        and set(d.outcome) == {1, 2, 3}
                        and d.trial.is_monotonic_increasing,
                        "labels",
                    )
                    data.append((d, a["maps"].astype(float)))
            check(mask.sum() > 20, "mask")
            runs = [(d, centered(x[:, mask])) for d, x in data]
            tests = {}
            for t, i in KEYS:
                ev = table[(table.subject == s) & (table.task == t) & (table.run == i)]
                tests[t, i] = ev, centered(np.load(f / f"{t}_{i}_24.npy")[:, mask])
            for name in CLASSES:
                b = train(runs, name)[0]
                for k in ["points", "U", "S", "P", "Q", "E"]:
                    vals = [
                        float(convert(ev, k, z @ b))
                        for (t, i), (ev, z) in tests.items()
                        if (t == A) == (k == "points")
                    ]
                    check(len(vals) == 2 and np.isfinite(vals).all(), "target")
                    if s in ids and method == "film" and name != "legacy":
                        prev = old[
                            (old.subject == s) & (old.model == name) & (old.target == k)
                        ]
                        np.testing.assert_allclose(
                            prev.adjusted.mean(), np.mean(vals), atol=1e-6
                        )
                    rows.append(
                        dict(
                            subject=s,
                            method=method,
                            model=name,
                            target=k,
                            r=np.mean(vals),
                        )
                    )
        for n in range(17, 19 if method == "film" else 20):
            d = pd.DataFrame(rows)
            t = d[(d.method == method) & d.subject.isin(people[:n])].pivot(
                index="subject", columns=["model", "target"], values="r"
            )
            check(len(t) == n and not t.isna().any().any(), "roster")
            for (k, name), x in t.items():
                reports.append(
                    dict(estimator=method, model=k, term=name, **estimate(x))
                )
            for k, x in differences(t).items():
                reports.append(
                    dict(estimator=method, model="paired", term=k, **estimate(x))
                )
            prior = ref[
                (ref.roi == "ventral")
                & (ref.n == n)
                & (ref.source == "available")
                & (ref.estimator == method)
                & (ref.clock == clock)
                & (ref.metric == "transfer")
            ]
            np.testing.assert_allclose(
                (t["legacy", "points"] - t["legacy", "U"]).mean(),
                prior["mean"].item(),
                atol=1e-6,
            )
    save("extension_people", rows)
    with (OUT / "extension.sha256").open("x") as stream:
        for p in sorted(files):
            print(digest(p), p, sep="  ", file=stream)
    z = pd.DataFrame(reports)
    for (m, n), v in z.groupby(["estimator", "n"]):
        for terms, family in [
            (["salience_U", "salience_S"], "salience2"),
            (["D_GN-NL", "points_GN-GL", "points_GN-NL"], "sources3"),
        ]:
            adjust_family(
                z, (z.estimator == m) & (z.n == n) & z.term.isin(terms), family
            )
    put("available_sources", z)
    rows = tsv(OUT / "profile_people.tsv").query("spec=='adjusted' and roi=='ventral'")
    m = rows.set_index(["subject", "run"])
    put(
        "regional_run_change",
        [
            dict(term=k, **estimate(m[k].unstack()[2] - m[k].unstack()[1]))
            for k in ["A", "B", "V", "H", "GL"]
        ],
    )
    print(
        "Checked available runs against previous GL reference for all samples and estimators"
    )


if __name__ == "__main__":
    main()
