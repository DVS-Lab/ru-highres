"""Check the actual archived and revised FEAT nuisance matrices without refitting."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from archived_design import setting, vest
from feat_queue import save_table
from feedback import TASKS, check, trials
from pilot import FD, MOTION, nuisance


def centered(values, standardize=False):
    x = np.asarray(values, dtype=float)
    check(x.ndim == 2 and np.isfinite(x).all(), "Invalid design")
    x = x - x.mean(axis=0)
    if standardize:
        check((x.std(axis=0) > 0).all(), "Constant confound")
        x /= x.std(axis=0)
    return x


def historical(table):
    components = [f"a_comp_cor_{k:02d}" for k in range(6)]
    cos = [k for k in table if k.startswith("cosine")]
    nss = [k for k in table if k.startswith("non_steady_state")]
    return cos + nss + MOTION + components + [FD], components


def film_command(folder):
    lines = (folder / "logs/feat3_stats").read_text(errors="replace").splitlines()
    commands = [line.split() for line in lines if "film_gls " in line]
    check(len(commands) > 0, "Missing FILM command")
    return commands


def old_run(project, sub, task, i):
    der = project / "derivatives"
    model = "01" if task == "affective" else "03"
    folder = der / "fsl" / sub / f"L1_task-{task[:3]}_model-{model}_run-{i:02}.feat"
    fsf = (folder / "design.fsf").read_text()
    path = (
        der / "fmriprep" / sub / "func" / f"{sub}_task-{task}_run-{i}_desc-confounds_regressors.tsv"
    )
    data = pd.read_csv(path, sep="\t")
    names, components = historical(data)
    metadata = json.loads(path.with_suffix(".json").read_text())
    x = data[names].fillna(0).to_numpy()
    np.testing.assert_allclose(np.loadtxt(folder / "confoundevs.txt"), x, rtol=0, atol=1e-9)
    design = vest(folder / "design.mat")
    check(design.shape == (326, 6 + len(names)), "Unexpected archived EV count")
    np.testing.assert_allclose(design[:, 6:], centered(x), rtol=0, atol=1e-5)
    durations = []
    for j in range(1, 7):
        key = setting(fsf, f"fmri(custom{j})")
        relative = Path(key.split("/EVfiles/")[-1])
        check(relative.parts[0] == sub and ".." not in relative.parts, "Bad EV path")
        ev = project / "EVfiles" / relative
        if not ev.exists() or not ev.stat().st_size:
            check(j == 6, "Missing task EV")
            durations.append(np.array([]))
        else:
            durations.append(np.loadtxt(ev, ndmin=2)[:, 1])
    feedback = np.concatenate(durations[:4])
    log = film_command(folder)
    return dict(
        old_cosines=sum(k.startswith("cosine") for k in names),
        old_nss=sum(k.startswith("non_steady") for k in names),
        old_combined=all(metadata[k]["Mask"] == "combined" for k in components),
        old_noest=all("--noest" in cmd for cmd in log),
        old_prewhiten=int(setting(fsf, "fmri(prewhiten_yn)")),
        old_highpass=int(setting(fsf, "fmri(temphp_yn)")),
        old_smoothing=float(setting(fsf, "fmri(smooth)")),
        old_feedback=len(feedback),
        old_one_second=np.allclose(feedback, 1),
        old_choices=len(durations[4]),
        old_misses=len(durations[5]),
    )


def check_events(events, log):
    check(len(log) == len(events) == 40, "Check run length")
    differences = []
    for row, trial in zip(events.itertuples(), log, strict=True):
        if trial["deckchoice"]:
            check(
                trial["deckchoice"] == row.deck
                and str(trial["choice"]) == row.outcome
                and abs(trial["feedback_onset"] - row.onset) <= 0.001,
                "Trial mismatch",
            )
            differences.append(row.choice_duration - trial["RT"])
        else:
            check(pd.isna(row.outcome) and np.isclose(row.choice_duration, 3.25), "Check miss")
    np.testing.assert_allclose(differences, 0.75, atol=1e-5, rtol=0)
    return len(differences)


def revised_run(batch, sub, task, i, events, raw):
    job = batch / "jobs" / sub
    key = f"{task}_{i}"
    folder = batch / "feat-lsa" / sub / (key + ".feat")
    path = (
        job
        / "derivatives"
        / sub
        / "func"
        / f"{sub}_task-{task}_run-{i:02}_desc-confounds_timeseries.tsv"
    )
    x, fd, names = nuisance(path)
    data = pd.read_csv(path, sep="\t")
    spike = data.filter(regex="^motion_outlier")
    np.testing.assert_array_equal(spike.sum(axis=1), (fd > 0.5) | (data.std_dvars > 1.5))
    columns = pd.read_csv(folder / "columns.tsv", sep="\t")
    np.testing.assert_allclose(columns.to_numpy(), vest(folder / "design.mat"), atol=1e-10)
    np.testing.assert_allclose(columns[names].to_numpy(), centered(x, True), atol=1e-8)
    hits = check_events(events, loadmat(raw, simplify_cells=True, variable_names=["data"])["data"])
    marker = json.loads((folder / "checked.json").read_text())
    check(
        marker["trials"] == hits and ("misses" in columns) == (hits < 40), "Check FEAT trial counts"
    )
    check(columns.shape[1] == len(names) + hits + 1 + int(hits < 40), "Unaccounted regressors")
    log = film_command(folder)
    return dict(
        new_prewhiten=all("--sa" in cmd and "--noest" not in cmd for cmd in log),
        new_cosines=sum(k.startswith("cosine") for k in names),
        new_nss=sum(k.startswith("non_steady") for k in names),
        spikes=len(spike.columns),
        frames_over_half_mm=int((fd > 0.5).sum()),
        dof=marker["dof"],
        feedback=hits,
    )


def audit(project, behavior, batch, out):
    subjects = json.loads((batch / "participants.json").read_text())
    check(
        set(subjects) == {d.name for d in (project / "derivatives/fsl").glob("sub-*")}
        and len(subjects) == 19,
        "Cohort changed",
    )
    rows = []
    for sub in subjects:
        folder = behavior / sub.removeprefix("sub-")
        for task in TASKS:
            events = trials(batch / "jobs" / sub / "pilot/input" / sub, task)
            logs = sorted(folder.glob(f"{folder.name}_{task[:3]}feedback_*.mat"))
            check(len(logs) == 2, "Missing original logs")
            for i, raw in enumerate(logs, 1):
                rows.append(
                    dict(
                        subject=sub,
                        task=task,
                        run=i,
                        **old_run(project, sub, task, i),
                        **revised_run(batch, sub, task, i, events[events.run == i], raw),
                    )
                )
    frame = pd.DataFrame(rows)
    print(
        frame.drop(columns=["subject", "task", "run"])
        .astype(float)
        .agg(["min", "median", "max", "sum"])
        .T
    )
    print("Runs with motion spikes:", (frame.spikes > 0).sum())
    print(
        "Reference choice-file count differs from delivered feedback:",
        (frame.old_choices != frame.feedback).sum(),
    )
    save_table(out, frame)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["project", "behavior", "batch", "out"]:
        parser.add_argument(arg, type=Path)
    audit(**vars(parser.parse_args()))
