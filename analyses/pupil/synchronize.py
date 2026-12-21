"""Candidate run-relative alignment, not a hardware-verified clock fit."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

SHIFTS = (-0.50, -0.25, -0.10, 0.0, 0.10, 0.25, 0.50)


def cleaned(z, hz, units):
    time = z["time"]
    x, _, area = z["samples"]
    bad = (area <= 0) | ~np.isfinite(area)
    if units == "PUPIL_AREA":
        area = np.sqrt(np.maximum(area, 0))
    elif units != "PUPIL_DIAMETER":
        raise ValueError("Unknown pupil units")
    for start, end in z["blinks"]:
        bad[np.searchsorted(time, start) : np.searchsorted(time, end, side="right")] = True
    bad = binary_dilation(bad, iterations=round(hz * 0.1))
    return np.where(bad, np.nan, area), np.where(bad, np.nan, x)


def window(time, data, onsets, start, stop, hz):
    left = np.searchsorted(time, onsets + start)
    right = np.searchsorted(time, onsets + stop)
    count = np.r_[0, np.cumsum(np.isfinite(data))]
    total = np.r_[0.0, np.cumsum(np.where(np.isfinite(data), data, 0.0))]
    n = count[right] - count[left]
    frac = np.minimum(1, n / ((stop - start) * hz))
    avg = np.divide(total[right] - total[left], n, out=np.full(n.shape, np.nan), where=n > 0)
    return avg, frac


def epochs(time, area, onsets, hz):
    base, b = window(time, area, onsets, -0.5, 0, hz)
    post, p = window(time, area, onsets, 0.5, 2.5, hz)
    good = (b >= 0.7) & (p >= 0.7)
    return pd.DataFrame(
        dict(
            baseline=base,
            post=post,
            baseline_fraction=b,
            post_fraction=p,
            usable=good,
            delta=np.where(good, post - base, np.nan),
        )
    )


def gaze_check(time, gaze, response, deck, hz):
    # Compare horizontal position at each response to the chosen deck.
    pos, frac = window(time, gaze, response, -0.20, 0.25, hz)
    valid = (frac >= 0.6) & (deck > 0)
    if valid.sum() < 10 or len(np.unique(deck[valid])) < 2 or np.std(pos[valid]) == 0:
        return np.nan
    return float(np.corrcoef(pos[valid], deck[valid])[0, 1])


def trial_table(z, folder, key):
    person, tag, run = key.split("_")
    task = {"aff": "affective", "inf": "informative"}[tag]
    file = folder / person / "func" / f"{person}_task-{task}_run-{int(run):02d}_events.tsv"
    rows = pd.read_csv(file, sep="\t").sort_values("onset")
    choices = rows[~rows.trial_type.str.startswith("feedback_")]
    fb = rows[rows.trial_type.str.startswith("feedback_")]
    deck = z["deckchoice"].astype(int)
    hit = deck > 0
    expected = ["missed_trial" if not d else f"choice_deck_{d}" for d in deck]
    if choices.trial_type.tolist() != expected or not np.allclose(
        fb.onset, z["feedback_onset"][hit], atol=0.001, rtol=0
    ):
        raise ValueError("Behavior and BIDS mismatch")
    if not np.allclose(choices.onset[hit], z["decisionphase_onset"][hit], atol=0.001, rtol=0):
        raise ValueError("Decision clock mismatch")
    return pd.DataFrame(
        dict(
            trial=np.flatnonzero(hit) + 1,
            deck=deck[hit],
            choice=z["decisionphase_onset"][hit],
            response=z["RT_onset"][hit],
            feedback=z["feedback_onset"][hit],
            outcome=fb.trial_type.str[-1].values,
        )
    )


def inspect_run(z, info, events):
    hz = info["hz"]
    t = z["time"]
    area, gaze = cleaned(z, hz, info["units"])
    deck = events.deck.to_numpy()
    resp = events.response.to_numpy()
    fb = events.feedback.to_numpy()
    trial = epochs(t, area, fb, hz)
    table = pd.concat([events, trial], axis=1)
    valid = np.isfinite(area)
    qc = dict(
        valid=valid.mean(),
        raw_positive=np.mean(z["samples"][2] > 0),
        answered=len(fb),
        usable=int(trial.usable.sum()),
        gaze_r=gaze_check(t, gaze, resp, deck, hz),
    )
    # Fixed shifts test uncertainty; none is chosen by maximizing the pupil response.
    for shift in SHIFTS:
        if shift:
            alt = epochs(t, area, fb + shift, hz)
            both = alt.usable & trial.usable
            qc[f"r_{shift}"] = (
                trial.delta[both].corr(alt.delta[both]) if both.sum() >= 10 else np.nan
            )
            qc[f"gaze_{shift}"] = gaze_check(t, gaze, resp + shift, deck, hz)
    qc["gaze_early"] = gaze_check(t, gaze, resp[: len(resp) // 2], deck[: len(deck) // 2], hz)
    qc["gaze_late"] = gaze_check(t, gaze, resp[len(resp) // 2 :], deck[len(deck) // 2 :], hz)
    for shift in (-4, 4):
        qc[f"control_{shift}"] = gaze_check(t, gaze, resp + shift, deck, hz)
    # Use tracker saccade starts as a second diagnostic, not an alignment target.
    s = z["saccades"][:, 0]
    edges = np.arange(-40, 81) * 0.025
    traces = {}
    for name, onsets in (("decision", events.choice.to_numpy()), ("feedback", fb)):
        hist = np.diff(np.searchsorted(s, onsets[:, None] + edges), axis=1)
        for half, rows in zip(("early", "late"), np.array_split(hist, 2), strict=True):
            traces[name + "_" + half] = rows.mean(axis=0) / 0.025
    traces["lag"] = edges[:-1] + 0.0125
    # Descriptive event-locked trace, standardized within trial by its own baseline.
    lag = np.arange(-25, 151) * 0.025
    value, fraction = window(t, area, fb[:, None] + lag, -0.0125, 0.0125, hz)
    ok = trial.usable.to_numpy()[:, None] & (fraction >= 0.5)
    relative = 100 * (value / trial.baseline.to_numpy()[:, None] - 1)
    count = ok.sum(axis=0)
    aa = np.divide(
        np.where(ok, relative, 0).sum(axis=0), count, out=np.full(len(lag), np.nan), where=count > 0
    )
    traces.update(pupil_lag=lag, pupil=aa)
    return qc, table, traces


def analyze(cache, bids, out):
    inventory = json.loads((cache / "inventory.json").read_text())
    out.mkdir(mode=0o700)
    audit = []
    for key, info in inventory.items():
        qc = dict(key=key, **info)
        audit.append(qc)
        if info["status"] != "ok":
            continue
        with np.load(cache / (key + ".npz"), allow_pickle=False) as data:
            z = dict(data)
        events = trial_table(z, bids, key)
        metrics, table, traces = inspect_run(z, info, events)
        qc.update(metrics)
        qc["clock_candidate"] = abs(info["end_delta"]) <= 0.25 and info["max_gap_ms"] <= 20
        qc["screen"] = qc["clock_candidate"] and qc["valid"] >= 0.5 and qc["usable"] >= 20
        table["relative_clock_candidate"] = qc["clock_candidate"]
        table["run_screen"] = qc["screen"]
        table.to_csv(out / (key + ".tsv"), sep="\t", index=False, na_rep="n/a")
        np.savez(out / (key + "_traces.npz"), **traces)
    pd.DataFrame(audit).to_csv(out / "audit.tsv", sep="\t", index=False, na_rep="n/a")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "bids", "out"):
        parser.add_argument(key, type=Path)
    analyze(**vars(parser.parse_args()))
