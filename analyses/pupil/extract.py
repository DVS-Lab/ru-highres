"""Extract native EyeLink samples and clock checks into private, per-run caches."""

import argparse
import json
import os
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
from eyelinkio import read_edf
from scipy.io import loadmat


def decode(path):
    # EyeLinkIO 0.3.0 builds an evenly spaced relative clock even across gaps.
    # Save the tracker's original millisecond column before it is discarded.
    module = import_module("eyelinkio.edf.read_edf")
    handlers = module._element_handlers
    original = handlers["VERSION"]
    clocks = []

    def capture(record):
        clocks.append(record["samples"][0].copy())
        return original(record)

    with patch.dict(handlers, VERSION=capture):
        obj = read_edf(path)
    (clock,) = clocks
    hz = obj.info["sfreq"]
    sec = (clock - clock[0]) / 1000
    if len(sec) != obj._samples.shape[1] or not np.all(np.diff(sec) > 0):
        raise ValueError("Non-monotonic or inconsistent EDF clock")
    if obj.info["sample_fields"] != ["xpos", "ypos", "ps"]:
        raise ValueError("Check sample columns")
    if obj.info["ps_units"] not in ("PUPIL_AREA", "PUPIL_DIAMETER"):
        raise ValueError("Unexpected pupil units")

    def native(seconds):
        return np.interp(seconds, obj._times, sec)

    def intervals(name):
        if name not in obj.discrete:
            return np.empty((0, 2))
        events = obj.discrete[name]
        return np.column_stack([native(events[k]) for k in ("stime", "etime")])

    summary = dict(
        hz=float(hz),
        units=obj.info["ps_units"],
        eye=obj.info["eye"],
        end=float(sec[-1]),
        samples=len(sec),
        max_gap_ms=float(np.diff(clock).max()),
        gaps=int((np.diff(clock) > 1500 / hz).sum()),
    )
    for key, field in (("inputs", "input"), ("buttons", "buttons")):
        events = obj.discrete[key]
        summary[key] = len(events)
        summary[key + "_changes"] = int(np.count_nonzero(np.diff(events[field])))
    messages = obj.discrete["messages"]
    summary["messages"] = len(messages)
    summary["late_messages"] = int((messages["stime"] > 0.1).sum())
    return dict(
        time=sec, samples=obj._samples, blinks=intervals("blinks"), saccades=intervals("saccades")
    ), summary


def extract(behavior, models, out):
    out.mkdir(mode=0o700)
    audit = {}
    for participant in sorted(models.glob("sub-*")):
        code = participant.name.removeprefix("sub-")
        folder = behavior / code
        for task in ("aff", "inf"):
            logs = sorted(folder.glob(f"{code}_{task}feedback_*.mat"))
            if len(logs) != 2:
                raise ValueError("Check run inventory")
            for number, log in enumerate(logs, 1):
                scan = int(log.stem.split("_")[-1])
                source = folder / f"{code}{task}{scan}.edf"
                key = f"{participant.name}_{task}_{number}"
                entry = audit[key] = dict(scan=scan, status="missing")
                if not source.is_file():
                    continue
                try:
                    data = loadmat(log, simplify_cells=True)
                    rows = data["data"]
                    if len(rows) != 40:
                        raise ValueError("Check trial count")
                    arrays, summary = decode(source)
                    entry.update(summary)
                    entry["duration"] = float(data["run_time"])
                    entry["end_delta"] = entry["end"] - entry["duration"]
                    for field in (
                        "decisionphase_onset",
                        "feedback_onset",
                        "RT_onset",
                        "deckchoice",
                    ):
                        arrays[field] = np.array([r[field] for r in rows])
                    np.savez(out / (key + ".npz"), **arrays)
                    entry["status"] = "ok"
                except Exception as error:
                    entry.update(status="error", error=str(error))
                print(key, entry["status"], flush=True)
    (out / "inventory.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    if any(row["status"] == "error" for row in audit.values()):
        raise ValueError("Inspect the incomplete inventory")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("behavior", "models", "out"):
        parser.add_argument(key, type=Path)
    extract(**vars(parser.parse_args()))
