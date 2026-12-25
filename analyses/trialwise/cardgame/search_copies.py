"""Inventory candidate scan copies, not participant contents, in study-specific roots."""

from pathlib import Path
import os
import re
import json
import nibabel as nib


def main():
    out = Path(os.environ["O"])
    token = os.environ["MISSING_LABEL"]
    if not token.isdigit():
        raise ValueError("Numeric scanner label required")
    match = re.compile(r"(?<!\d)" + token + r"(?!\d)")
    rows = []
    errors = []
    for base in os.environ["STUDY_SEARCH_ROOTS"].split(os.pathsep):
        root = Path(base)
        if not root.is_absolute() or not root.is_dir() or len(root.parts) < 5:
            raise ValueError("Specify a study folder")
        for folder, dirs, files in os.walk(
            root, onerror=lambda e: errors.append(e.filename)
        ):
            dirs[:] = [
                d
                for d in dirs
                if not d.startswith(".")
                and not re.fullmatch(r"(?:sub-)?\d{3}", d)
                or d in (token, "sub-" + token)
            ]
            for name in files:
                if name.startswith("."):
                    continue
                path = Path(folder) / name
                rel = str(path.relative_to(root))
                if name.lower().endswith(
                    (
                        ".zip",
                        ".tar",
                        ".tgz",
                        ".tar.gz",
                        ".tar.bz2",
                        ".7z",
                        ".rar",
                        ".tar.xz",
                    )
                ):
                    rows.append(dict(path=str(path), kind="archive"))
                    continue
                if not match.search(rel):
                    continue
                if name.lower().endswith((".dcm", ".ima")):
                    rows.append(dict(path=folder, kind="dicom"))
                    break
                if name.lower().endswith(
                    (".nii", ".nii.gz", ".hdr", ".img", ".img.gz")
                ):
                    try:
                        obj = nib.load(path)
                        if len(obj.shape) > 3 and obj.shape[-1] >= 16:
                            rows.append(
                                dict(path=str(path), kind="series", shape=obj.shape)
                            )
                    except (OSError, ValueError, nib.filebasedimages.ImageFileError):
                        errors.append(str(path))
    (out / "candidates.json").write_text(
        json.dumps(dict(records=rows, errors=errors), indent=2)
    )
    print("Candidates", len(rows), "unreadable", len(errors))


if __name__ == "__main__":
    main()
