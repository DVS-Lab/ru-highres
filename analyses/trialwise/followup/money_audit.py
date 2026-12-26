"""Check the monetary feedback chain without exporting source files or identifiers."""

import os
import re
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.io import loadmat
from study import put, roots
from prepare import js
from manuscript_stats import tsv


def reconstruct(high, card):
    return np.where(card == 5, 2, np.where((card > 5) == high, 3, 1))


def inspect_run(job):
    s, run = job
    b = Path(os.environ["BEHAV"])
    n = s[4:]
    source = b / n / f"{n}_GuessingGame{run}.mat"
    data = pd.DataFrame(loadmat(source, simplify_cells=True)["data"])
    data["trial"] = np.arange(1, len(data) + 1)
    d = data[data.lapse == 0]
    estimated = reconstruct(d.ishigh.to_numpy(), d.cardvalue.to_numpy())
    out = dict(
        slots=len(data),
        hits=len(d),
        neutral=(d.outcome == 2).sum(),
        fives=(d.cardvalue == 5).sum(),
        mismatch=(estimated != d.outcome).sum(),
        invalid=(~d.ishigh.isin([0, 1]) | ~d.cardvalue.isin(range(1, 10))).sum(),
    )
    f = Path(os.environ["G"]) / "film24" / s / f"card_{run}.feat" / "trials.tsv"
    a = tsv(f)
    out["film_match"] = all(
        np.array_equal(a[k], d[k]) for k in ["outcome", "ishigh", "trial"]
    ) and np.allclose(a.onset, d.feedback_onset, atol=1e-4, rtol=0)
    ev = b / "EV_files_GuessingGame" / n / f"run{run}"
    for label, k in [("gain", 3), ("loss", 1), ("neutral", 2)]:
        file = ev / (label + ".txt")
        out[label + "_ev"] = int(file.exists())
        if file.exists():
            observed = np.loadtxt(file, ndmin=2)
            given = d[d.outcome == k].feedback_onset.to_numpy()
            out[label + "_match"] = len(given) == len(observed) and (
                not len(given) or np.allclose(observed[:, 0], given, rtol=0, atol=1e-4)
            )
    return out, d.set_index("trial").outcome


def search(o, schedule):
    backup = Path(os.environ["BEHAV"]).parents[1]
    areas = [
        backup / "rutgers-highres",
        backup / "ru-highres",
        Path(os.environ["H"]).parent / "ru-highres",
    ]
    rows = []
    for j, root in enumerate(areas):
        for base, dirs, files in os.walk(root):
            dirs[:] = [
                n
                for n in dirs
                if n.lower()
                not in {
                    "derivatives",
                    "fmriprep",
                    "mriqc",
                    "bids",
                    "raw_mr",
                    "ds-ruhr",
                    "evfiles",
                    "ev_files_guessinggame",
                    "node_modules",
                }
                and not n.startswith((".", "sub-"))
            ]
            for name in files:
                if name.startswith(".") or not re.search(
                    r"(guess|cardgame).*\.m$|^outcomes.*\.mat$", name, re.I
                ):
                    continue
                p = Path(base) / name
                if p.is_symlink() or p.stat().st_size > 5000000:
                    continue
                row = dict(
                    area=j,
                    source=str(p),
                    checksum=hashlib.sha256(p.read_bytes()).hexdigest(),
                    kind=p.suffix,
                )
                if p.suffix.lower() == ".m":
                    code = re.sub(r"%[^\n]*", "", p.read_text(errors="replace"))
                    compact = re.sub(r"\s", "", code.lower())
                    row.update(
                        recode="ifoutcome==2" in compact
                        and "outcome=1;" in compact
                        and "outcome=3;" in compact,
                        saves=".outcome=outcome" in compact,
                        loads="outcomes.mat" in compact,
                    )
                else:
                    a = loadmat(
                        p, variable_names=["outcomes"], simplify_cells=True
                    ).get("outcomes")
                    row.update(same=np.array_equal(np.ravel(a), schedule))
                rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(o / "scripts.tsv", sep="\t", index=False)
        print(df.drop(columns=["source", "checksum"]).to_string(index=False))
    print("candidate files", len(rows))


def main():
    o, *_ = roots()
    ids = js(Path(os.environ["CARD"]) / "eligible.json")
    with ThreadPoolExecutor(4) as pool:
        res = list(pool.map(inspect_run, [(s, j) for s in ids for j in (1, 2)]))
    meta = pd.DataFrame([r for r, x in res])
    labels = pd.concat([x for r, x in res], axis=1, ignore_index=True).sort_index()
    values = meta.sum().to_dict()
    values.update(
        runs=len(res),
        people=len(ids),
        positions=len(labels),
        inconsistent=(labels.nunique(axis=1) != 1).sum(),
    )
    put("provenance", [values])
    print(values)
    search(o, labels.bfill(axis=1).iloc[:, 0].values)


if __name__ == "__main__":
    main()
