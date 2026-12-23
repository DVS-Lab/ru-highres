"""Identify small MATLAB postscan candidates by structure, not just filename."""

import argparse
import csv
import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from scipy.io import loadmat

LIMIT = 2 * 1024**2
HEADER = re.compile(r"Platform:\s*([^,]+),\s*Created on:\s*(.+)")
FIELDS = ["source", "kind", "items", "platform", "created", "sha256"]


def identify(source, raw):
    if not raw.startswith(b"MATLAB") and not source.lower().endswith(".mat"):
        return None
    match = HEADER.search(raw[:116].decode("ascii", errors="replace").strip(" \x00"))
    platform, created = match.groups() if match else ("", "")
    row = dict(
        source=source,
        platform=platform,
        created=created,
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    try:
        mat = loadmat(BytesIO(raw), variable_names=["accuracy", "trialease", "data"])
        if {"accuracy", "trialease"} <= mat.keys():
            n = mat["accuracy"].size
            kind = (
                "bonus_candidate"
                if n == mat["trialease"].size == 12
                else "other_accuracy"
            )
        elif "data" in mat and {"condition", "exchange", "price"} <= set(
            mat["data"].dtype.names or ()
        ):
            n = mat["data"].size
            kind = "wtp_candidate" if n == 108 else "other_exchange"
        else:
            return None
        return dict(row, kind=kind, items=n)
    except Exception as exc:
        return dict(row, kind=f"unparsed:{type(exc).__name__}")


def candidates(path):
    # Read only small, local files. Never unpack an archive onto the drive.
    if path.is_symlink() or not path.is_file() or path.name.startswith("._"):
        return
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                if entry.is_dir() or Path(entry.filename).name.startswith("._"):
                    continue
                if entry.file_size <= LIMIT and entry.filename.lower().endswith(".mat"):
                    yield identify(f"{path}!{entry.filename}", archive.read(entry))
    elif path.stat().st_size <= LIMIT:
        with path.open("rb") as stream:
            head = stream.read(8)
            if head.startswith(b"MATLAB") or path.suffix.lower() == ".mat":
                yield identify(str(path), head + stream.read(LIMIT))


def inventory(roots):
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)

        def fail(exc):
            raise exc

        for parent, dirs, names in os.walk(root, onerror=fail):
            dirs[:] = sorted(d for d in dirs if d not in {".git", "__MACOSX"})
            for name in sorted(names):
                path = Path(parent) / name
                try:
                    for row in candidates(path):
                        if row is not None:
                            yield row
                except (OSError, BadZipFile, RuntimeError) as exc:
                    yield dict(
                        source=str(path), kind=f"unreadable:{type(exc).__name__}"
                    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(inventory(args.roots))
