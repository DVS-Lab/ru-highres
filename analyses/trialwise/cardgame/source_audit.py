"""Read selected scanner tags only. Keep the linkage ledger on the analysis host."""

import os
import re
from pathlib import Path

import pandas as pd
from pydicom import dcmread

from study import roots, put
from prepare import js


def header(f):
    return dcmread(
        f,
        stop_before_pixels=True,
        specific_tags=[
            "PatientAge",
            "PatientSex",
            "InstanceNumber",
            "SeriesNumber",
            "RepetitionTime",
            "SeriesInstanceUID",
            "AcquisitionNumber",
            "AcquisitionTime",
            "NumberOfTemporalPositions",
        ],
    )


def files(path):
    return sorted(q for q in path.glob("*.dcm") if not q.name.startswith("."))


def age(ds):
    a = str(ds.get("PatientAge", "")).strip()
    if re.fullmatch(r"[0-9]+Y", a) and 0 < int(a[:-1]) < 100:
        return int(a[:-1])
    return None


def main():
    o, w, g, h = roots()
    t = Path(os.environ["T"])
    groups = js(w / "groups.json")
    games = js(g / "participants.json")
    table = pd.read_csv(t / "derivatives/participants.tsv", sep="\t").set_index(
        "participant_id", verify_integrity=True
    )
    people = []
    series = []
    for s in sorted(groups["all21"], key=lambda s: s in games):
        raw = t / (os.environ["RU_DICOM_PREFIX"] + s.split("-")[-1])
        demo = set()
        cards = 0
        for folder in sorted(raw.glob("*/*")):
            if (
                not folder.is_dir()
                or "bold" not in folder.name.lower()
                or "registration" in folder.name.lower()
            ):
                continue
            paths = files(folder)
            if not paths:
                continue
            ds = header(paths[0])
            demo.add((age(ds), str(ds.get("PatientSex", "")).strip()))
            is_card = "card" in folder.name.lower()
            cards += int(is_card)
            row = dict(
                subject=s,
                series=int(ds.SeriesNumber),
                card=is_card,
                count=len(paths),
                tr=float(ds.RepetitionTime),
            )
            if is_card and s not in games:
                tags = list(map(header, paths))
                nums = [int(j.InstanceNumber) for j in tags]
                present = set(nums)
                holes = sorted(set(range(min(nums), max(nums) + 1)) - present)
                row.update(
                    first=min(nums),
                    last=max(nums),
                    duplicates=len(nums) - len(present),
                    interior=len(holes),
                    holes=",".join(map(str, holes)),
                    uid_count=len({j.SeriesInstanceUID for j in tags}),
                    expected=str(ds.get("NumberOfTemporalPositions", "")),
                )
                print(
                    "Unmatched card",
                    {k: v for k, v in row.items() if k not in {"subject", "holes"}},
                    flush=True,
                )
            series.append(row)
        if len(demo) != 1:
            raise ValueError("Inconsistent or absent demographic fields")
        years, sex = demo.pop()
        people.append(dict(subject=s, age=years, sex=sex, card=cards))
        if s not in games:
            print(
                "Unmatched: series, age and sex present",
                cards,
                years is not None,
                bool(sex),
                flush=True,
            )
    d = pd.DataFrame(people).set_index("subject")
    d.join(table[["age", "sex"]], rsuffix="_derived").to_csv(
        o / "demographics.tsv", sep="\t", mode="x"
    )
    pd.DataFrame(series).to_csv(o / "series.tsv", sep="\t", mode="x", index=False)
    a = d.index.intersection(table.index)
    print(
        "Overlapping rows; mismatches age, sex",
        len(a),
        sum(d.loc[a, "age"] != table.loc[a, "age"]),
        sum(d.loc[a, "sex"] != table.loc[a, "sex"]),
        flush=True,
    )
    rows = []
    for name in ["archive", "screen19", "all21", "paired"]:
        ids = (
            groups[name]
            if name != "paired"
            else [s for s in groups["screen19"] if s in games]
        )
        q = d.loc[ids]
        rows.append(
            dict(
                cohort=name,
                n=len(ids),
                ages=q.age.count(),
                age_mean=q.age.mean(),
                age_sd=q.age.std(),
                age_min=q.age.min(),
                age_max=q.age.max(),
                female=(q.sex == "F").sum(),
                male=(q.sex == "M").sum(),
                two_card_labels=(q.card == 2).sum(),
            )
        )
    put("scanner_summary", rows)


if __name__ == "__main__":
    main()
