"""Descriptive choice summaries by displayed feedback, separately by study.

Use the existing cardgame, cardvalue, pass2 and trialwise module paths.
The earlier task has three point values; keep its middle value separate.
The current task retains the published analysis bins (1–2 and 3–4).
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def measures(d, levels):
    """Average within-person repeat proportions, never bridge a missing choice."""
    out = []
    valid = d[d.eligible]
    if not valid.state.eq("shown").all() or not valid.stay.isin([0, 1]).all():
        raise ValueError("Feedback or response missing")
    for game, g in valid.groupby("task"):
        if game == "ACT":
            bins = (
                {"1": [1], "2": [2], "3": [3]}
                if levels == 3
                else {"1-2": [1, 2], "3-4": [3, 4]}
            )
            groups = {k: g.points.isin(v) for k, v in bins.items()}
        else:
            probs = (
                {"1/6": 1 / 6, "1/3": 1 / 3, "1/2": 1 / 2}
                if levels == 3
                else {f"{i * 10}%": i / 10 for i in range(1, 5)}
            )
            groups = {k: np.isclose(g.programmed, v) for k, v in probs.items()}
        if not np.all(np.sum(list(groups.values()), axis=0) == 1):
            raise ValueError("Unexpected outcome")
        for label, keep in groups.items():
            s = g[keep].groupby("person").stay.mean()
            if len(s) != d.person.nunique():
                raise ValueError("Missing outcome support")
            half = t.ppf(0.975, len(s) - 1) * s.sem()
            out.append(
                dict(
                    game=game,
                    level=label,
                    participants=len(s),
                    transitions=len(g[keep]),
                    mean=s.mean(),
                    low=s.mean() - half,
                    high=s.mean() + half,
                )
            )
    return pd.DataFrame(out)


def manifest(path):
    return {
        name.removeprefix("./"): digest
        for digest, name in (
            line.split(None, 1) for line in path.read_text().splitlines()
        )
    }


def check_file(file, root, sums):
    if (
        hashlib.sha256(file.read_bytes()).hexdigest()
        != sums[str(file.relative_to(root))]
    ):
        raise ValueError("Input did not match release")


def verify_eligibility(d):
    """Cross-check every transition using the next scheduled response in its run."""
    ordered = d.sort_values(["person", "scan", "trial"])
    following = ordered.groupby(["person", "scan"]).deck.shift(-1)
    expected = ordered.state.eq("shown") & following.notna()
    if not np.array_equal(ordered.eligible, expected):
        raise ValueError("Transition eligibility differs from the trial record")


def run(args):
    from history_bridge import observe, read_runs

    roster = args.postscan / "groups.json"
    check_file(roster, args.postscan, manifest(args.postscan / "SHA256SUMS"))
    screened = json.loads(roster.read_text())["screen19"]
    sums = manifest(args.recovery / "recovery.sha256")
    tables = []
    for k, folder, study, n in [
        (3, args.earlier, "2016", 33),
        (4, args.present, "Present", 19),
    ]:
        codes = (
            sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name.isdigit())
            if k == 3
            else [s.removeprefix("sub-") for s in screened]
        )
        if len(codes) != n or len(set(codes)) != n:
            raise ValueError("Sample mismatch")
        rows = []
        for code in codes:
            for f in (folder / code).glob("*feedback_[1-4].mat"):
                check_file(f, args.recovery, sums)
            rows.extend(read_runs(folder / code, code, k))
        d = observe(pd.DataFrame(rows), k)
        verify_eligibility(d)
        result = measures(d, k)
        result.insert(0, "study", study)
        if k == 4:
            published = pd.read_csv(args.regional_choice)
            baseline = published.set_index("Key").loc[
                [900007, 900009, 900012, 900014, 900016, 900018]
            ]
            cols = ["mean", "low", "high"]
            np.testing.assert_allclose(result[cols], baseline[cols], atol=1e-10, rtol=0)
        tables.append(result)
    pd.concat(tables, ignore_index=True).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in [
        "recovery",
        "earlier",
        "present",
        "postscan",
        "regional-choice",
        "output",
    ]:
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
