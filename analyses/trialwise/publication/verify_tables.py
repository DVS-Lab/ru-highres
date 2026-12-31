"""Match each exported estimate to a frozen table row via an external index."""

import argparse
import csv
import math
import re
from pathlib import Path

from figures import records, verify


def close(s, t):
    if s == t:
        return True
    if not s or not t:
        return False
    return math.isclose(float(s), float(t), abs_tol=1e-13, rel_tol=5.1e-9)


def audit(root, index, exports):
    derived = {}
    lookup = {}
    checked = set()
    tables = {}
    with index.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            match = re.match(r"^(\d+)\s", row[0])
            if not match:
                continue
            key = match.group(1)
            if key in lookup:
                raise ValueError("Repeated source index key")
            release = (root / row[1]).resolve()
            if not release.is_relative_to(root.resolve()):
                raise ValueError("Release path")
            if release not in checked:
                verify(release)
                checked.add(release)
            path = (release / "tables" / row[2]).resolve()
            if not path.is_relative_to(release):
                raise ValueError("Table path")
            if path not in tables:
                tables[path] = records(path)
            line = int(row[3])
            if line < 2:
                raise ValueError("Invalid line number")
            lookup[key] = tables[path][line - 2]
    n = 0
    for file in sorted(exports.glob("*.csv")):
        with file.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if len(row) != len(header) or header[0] != "Key":
                    raise ValueError("Invalid export schema")
                source = lookup.pop(row[0])
                if header[-1] == "Mean spatial r":
                    pairs = [(row[-1], source["r"])]
                else:
                    cols = ["n", "mean", "low", "high", "se", "t", "F", "p", "overlap"]
                    pairs = [
                        (val, source.get(k, ""))
                        for k, val in zip(cols, row[8:17], strict=True)
                        if val
                    ]
                    if row[18]:
                        pairs.append((row[18], source["coef"]))
                    for term in row[17].split(" | "):
                        if not term:
                            continue
                        k, v = term.split("=")
                        if k in source:
                            pairs.append((v, source[k]))
                        elif k == "holm8":
                            derived.setdefault(
                                (
                                    source["sample"],
                                    source["model"],
                                    source["terms"],
                                    source["mask"],
                                ),
                                [],
                            ).append((float(source["p"]), float(v)))
                        else:
                            raise ValueError("Unrecognized adjustment")
                if not pairs or not all(close(s, t) for s, t in pairs):
                    raise ValueError(f"Value mismatch at key {row[0]}")
                n += 1
    if lookup or not n:
        raise ValueError("Unmatched or missing exports")
    for family in derived.values():
        if len(family) != 8:
            raise ValueError("Incomplete trend family")
        previous = 0.0
        for i, (probability, expected) in enumerate(sorted(family)):
            previous = min(1.0, max(previous, (len(family) - i) * probability))
            if not close(previous, expected):
                raise ValueError("Trend adjustment mismatch")
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "index", "exports"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(audit(a.root, a.index, a.exports), "aggregate rows verified")
