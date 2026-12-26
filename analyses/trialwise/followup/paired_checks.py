"""Exploratory paired checks prompted by the A1 results. No new target search."""

from pathlib import Path
import os
import hashlib
from cohorts import groups, stats
from manuscript_stats import tsv
from study import roots, put, REGS


def main():
    o, *_ = roots()
    d = tsv(o / "slopes.tsv")
    records = []
    for sample, g in groups().items():
        for method in ["ar", "film"]:
            data = (
                d[d.subject.isin(g)]
                .pivot(
                    index="subject",
                    columns=["roi", "spec", "target", "run"],
                    values=method,
                )
                .sort_index(axis=1)
            )
            for roi in REGS:
                diffs = {}
                for target in ["points", "expectedness"]:
                    adjusted = data[roi, "adjusted", target]
                    start = data[roi, "four", target]
                    diffs[target] = adjusted[2] - adjusted[1]
                    for k, y in [
                        ("run2_minus_run1", diffs[target]),
                        ("adjustment", adjusted.mean(axis=1) - start.mean(axis=1)),
                        (
                            "VS_minus_region",
                            data["ventral", "adjusted", target].mean(axis=1)
                            - adjusted.mean(axis=1),
                        ),
                    ]:
                        if k == "VS_minus_region" and roi == "ventral":
                            continue
                        records.append(
                            dict(
                                sample=sample,
                                method=method,
                                roi=roi,
                                target=target,
                                comparison=k,
                                **stats(y, flip=roi == "ventral"),
                            )
                        )
                records.append(
                    dict(
                        sample=sample,
                        method=method,
                        roi=roi,
                        target="expectedness_minus_points",
                        comparison="run2_minus_run1",
                        **stats(
                            diffs["expectedness"] - diffs["points"],
                            flip=roi == "ventral",
                        ),
                    )
                )
    put("posthoc", records)
    # A second archive can corroborate preservation but not independent collection.
    root = Path(os.environ["BEHAV"])
    alt = root.parents[1] / "highressingletrial"
    files = matches = ev = equal = 0
    for s in groups()["paired"]:
        n = s[4:]
        for run in [1, 2]:
            name = f"{n}_GuessingGame{run}.mat"
            for k in [
                Path(n) / name,
                *[
                    Path("EV_files_GuessingGame") / n / f"run{run}" / (c + ".txt")
                    for c in ["gain", "loss", "neutral"]
                ],
            ]:
                a, b = root / k, alt / "Behavior" / k
                if a.is_file() and b.is_file():
                    same = (
                        hashlib.sha256(a.read_bytes()).digest()
                        == hashlib.sha256(b.read_bytes()).digest()
                    )
                    if k.suffix == ".mat":
                        files += 1
                        matches += same
                    else:
                        ev += 1
                        equal += same
    found = []
    for folder in [
        alt / "Behavior",
        alt / "Scripts",
        alt / "guessinggame",
        root.parents[1] / "ru-highres" / "Code",
        root.parents[1] / "ru-highres" / "EVfiles",
    ]:
        for base, dirs, names in os.walk(folder):
            dirs[:] = [
                v
                for v in dirs
                if not v.startswith((".", "sub-"))
                and not v[:1].isdigit()
                and v not in ("derivatives", "bids", "EV_files_GuessingGame")
            ]
            for name in names:
                if (
                    not name.startswith(".")
                    and name.lower().endswith((".m", ".mat", ".m~", ".asv"))
                    and ("guess" in name.lower() or "outcomes" in name.lower())
                ):
                    found.append(str(Path(base) / name))
    (o / "additional_scripts.txt").write_text("\n".join(found))
    put(
        "copies",
        [
            dict(
                logs=files,
                identical_logs=matches,
                events=ev,
                identical_events=equal,
                candidates=len(found),
            )
        ],
    )


if __name__ == "__main__":
    main()
