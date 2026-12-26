"""Release-level cross-checks and compact aggregate tables; no new imaging models."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from manuscript_stats import tsv
from cohorts import groups
from study import put
from feedback import check
from value_data import OUT, CARD, PRIOR, W, estimate
from choice_audit import main_events
from prepare import digest


def main():
    def data(name):
        return tsv(OUT / "export" / (name + ".tsv"))

    for stage in [
        "check_value",
        "legacy",
        "design_support",
        "value_profile",
        "value_recovery",
        "value_score",
        "choice_audit",
        "value_location",
        "value_verify",
        "value_summary",
        "value_plot",
        "value_available",
    ]:
        check((OUT / (stage + ".exit")).read_text().strip() == "0", stage)
    check(
        len(data("simulated_recovery")) == 28
        and data("simulated_recovery").groups.eq(1000).all(),
        "scenarios",
    )
    q = data("primary")
    check(q.n.eq(17).all() and q.holm.notna().sum() == 5, "paired contrasts")
    d = data("source_tests")
    check(d.holm.notna().sum() == 4, "source family")
    a = tsv(OUT / "common_events.tsv")
    b = main_events()
    check(len(a) == len(b) == 3040, "common table")
    np.testing.assert_allclose(a.forecast, b.forecast, equal_nan=True)
    np.testing.assert_allclose(a.stay, b.stay, equal_nan=True)
    x = tsv(OUT / "source.tsv")
    check(x.auc.notna().all() and len(x) == 17 * 2 * 4 * 9, "source folds")
    failures = (
        tsv(OUT / "unavailable.tsv")
        if (OUT / "unavailable.tsv").exists()
        else pd.DataFrame()
    )
    if len(failures):
        put(
            "unavailable",
            failures.groupby(["model", "source", "reason"])
            .size()
            .rename("people")
            .reset_index(),
        )
    support = data("support")
    reference = tsv(W / "export/retained.tsv").set_index("metric")
    for key, old in [
        ("U", "shift_pp"),
        ("S", "surprise_bits"),
        ("U_unique", "U_net_surprise_total"),
        ("P", "programmed"),
    ]:
        r = support.query(
            "sample=='main' and term==@key and mode=='adjusted' and metric=='retained'"
        )
        np.testing.assert_allclose(
            r["median"].item(), reference.loc[old, "median"], atol=1e-7
        )
    # Use the new file for added estimates; carry prior mixed effects and replay checks unchanged.
    repeat = tsv(PRIOR / "export/repeat.tsv")
    choice = data("choice_main")
    for tag in ["main", "paired"]:
        for task, new in [
            ("affective", "ACT"),
            ("informative", "ICT"),
            ("ACT-ICT", "ACT-ICT"),
        ]:
            old = repeat[
                (repeat["sample"] == tag)
                & (repeat.spec == "pooled")
                & (repeat.task == task)
            ]
            z = choice[
                (choice["sample"] == tag)
                & (choice.task == new)
                & choice.term.isin(["difference", "interaction"])
            ]
            np.testing.assert_allclose(
                z[["mean", "low", "high", "p"]], old[["mean", "low", "high", "p"]]
            )
    put("previous_choice", repeat[repeat["sample"].isin(["main", "paired"])])
    mixed = tsv(CARD / "export/mixed.tsv")
    put(
        "previous_mixed", mixed[mixed.term.isin(["point2", "point3", "point4", "info"])]
    )
    other = Path(os.environ["LEARN"]) / "export/replay.tsv"
    put("previous_replay", tsv(other))
    put("previous_conditional", tsv(W / "export/stay_conditional.tsv"))
    levels = data("regional_profile")
    previous = tsv(CARD / "betas.tsv")
    for k, t in enumerate(["loss", "neutral", "gain"], 1):
        old = previous.query(
            "roi=='ventral' and task=='card' and term==@name",
            local_dict={"name": f"level{k}"},
        )
        now = levels.query("roi=='ventral' and run==0 and spec=='prior' and term==@t")
        np.testing.assert_allclose(now["mean"].item(), old.value.mean(), atol=1e-6)
    entries = []
    for key, n in [("main", 19), ("paired", 17)]:
        z = a[a.person.isin(groups()[key])]
        people = z.groupby("person").task.nunique()
        check(len(people) == n and people.eq(2).all(), "main tasks")
        for task, g in z.groupby("task"):
            entries.append(
                dict(
                    sample=key,
                    task=task,
                    n=n,
                    runs=2 * n,
                    scheduled=len(g),
                    delivered=g.display.count(),
                    adjacent=g.stay.count(),
                )
            )
    cards = tsv(OUT / "cards.tsv")
    entries.append(
        dict(
            sample="paired",
            task="CardGame",
            n=17,
            runs=34,
            scheduled=1530,
            delivered=len(cards),
            adjacent=data("choice_card").pairs.iloc[0],
        )
    )
    for key, n, nruns in [("available_FILM", 18, 35), ("available_GLS", 19, 37)]:
        entries.append(dict(sample=key, task="CardGame", n=n, runs=nruns))
    put("samples", entries)
    # Same unit as the question: chance that at least one strict preference reversed.
    items = tsv(OUT / "items.tsv")
    f = tsv(OUT / "priorities.tsv")
    for sample in ("main", "paired"):
        check(
            f[f.subject.isin(groups()[sample])].shape[0] == 2 * len(groups()[sample]),
            "runs",
        )
    evidence = []
    for sample in ("main", "paired"):
        for label in ["wrong", "tie", "margin"]:
            z = (
                items[items.subject.isin(groups()[sample])]
                .groupby("subject")[label]
                .mean()
            )
            evidence.append(dict(sample=sample, measure=label, **estimate(z)))
    put("evidence_summary", evidence)
    paths = [other, CARD / "betas.tsv", W / "src/evidence.py"]
    paths.extend((W / "cache").glob("*/*_fit.npz"))
    paths.extend((W / "cache").glob("*/done.json"))
    paths.extend((W / "src/fieldmap_pilot").glob("*.py"))
    paths.append(Path(os.environ["G"]) / "sources.json")
    from prepare import js

    for s, source in js(paths[-1]).items():
        if s not in groups()["paired"]:
            continue
        job = Path(source["batch"])
        paths.extend((job / "refs").glob("*xfm.h5"))
        paths.extend(
            (job / "jobs" / s / "derivatives" / s / "anat").glob(
                "*from-MNI152NLin2009cAsym_to-T1w*.h5"
            )
        )
    with (OUT / "additional.sha256").open("x") as stream:
        for p in sorted(set(paths)):
            print(digest(p), p, sep="  ", file=stream)
    print(
        "Verified roster, models, calibration, choice, retained variance and historical levels"
    )


if __name__ == "__main__":
    main()
