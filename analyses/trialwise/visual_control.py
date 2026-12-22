"""Anatomical visual coverage and held-out feedback identity from checked FEAT runs."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from sklearn.preprocessing import StandardScaler

from estimates import eligibility
from feedback import TASKS, check
from feat_queue import save_table
from reliability import metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fieldmap_pilot"))
from compare import one, to_anatomy, voxels  # noqa: E402
from roi_audit import read_bridge  # noqa: E402

ATLASES = {
    "Juelich/Juelich-maxprob-thr25-2mm.nii.gz": "d2209b9f70c6e273d44ef36a10b5ef4f96b1b6f81fed696dbe70320d252e700d",
    "HarvardOxford/HarvardOxford-cort-maxprob-thr25-2mm.nii.gz": "7397ffdbae7559e0f0aa6237f998dc0f6aca3f9db9009f6ffa637c0c62b686ca",
}
REGIONS = ("V1V2", "pole")
SHUFFLES = 999


def load_atlases():
    result = []
    for name, digest in ATLASES.items():
        path = Path(os.environ["FSLDIR"]) / "data/atlases" / name
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Unexpected atlas")
        result.append(sitk.ReadImage(str(path)))
    return result


def coverage(batch, sub, atlases, out):
    p = batch / "jobs" / sub / "derivatives" / sub
    masks = [
        p / "func" / f"{sub}_task-{t}_run-{r:02}_space-T1w_desc-brain_mask.nii.gz"
        for t in TASKS
        for r in (1, 2)
    ]
    ref = nib.load(masks[0])
    runs = np.stack([voxels(f, ref) > 0 for f in masks])
    common = runs.all(axis=0)
    # Count posterior atlas tissue even beyond the exported grid. Pad labels only.
    base = sitk.ReadImage(str(masks[0]))
    margin = 12
    padded = sitk.ConstantPad(sitk.Cast(base, sitk.sitkUInt8), [margin] * 3, [margin] * 3, 0)
    bridge = read_bridge(one(batch / "refs", "*xfm.h5"))
    subject = sitk.ReadTransform(str(one(p / "anat", "*from-MNI152NLin2009cAsym_to-T1w*.h5")))
    transform = sitk.CompositeTransform([bridge, subject])
    j, h = [to_anatomy(a, padded, transform).T for a in atlases]
    # Max-probability labels are the corresponding XML index plus one.
    labels = {
        "V1V2": np.isin(j, [81, 82, 83, 84]),
        "pole": h == 48,
        "V1_L": j == 81,
        "V1_R": j == 82,
        "V2_L": j == 83,
        "V2_R": j == 84,
    }
    result = []
    maps = {}
    for name, full in labels.items():
        total = int(full.sum())
        check(
            total > 0 and all(not np.take(full, [0, -1], axis=i).any() for i in range(3)),
            "Inspect atlas and padded boundaries",
        )
        region = full[margin:-margin, margin:-margin, margin:-margin]
        overlap = common & region
        counts = [int(m[region].sum()) for m in runs]
        result.append(
            dict(
                subject=sub,
                region=name,
                atlas_voxels=total,
                on_grid=int(region.sum()),
                common=int(overlap.sum()),
                fraction=float(overlap.sum() / total),
                affective_1=counts[0],
                affective_2=counts[1],
                informative_1=counts[2],
                informative_2=counts[3],
            )
        )
        if name in REGIONS:
            maps[name] = overlap
    np.savez_compressed(out / "masks.npz", affine=ref.affine, **maps)
    save_table(out / "coverage.tsv", pd.DataFrame(result))


def shuffle_labels(y, deck, rng, n):
    labels = np.tile(y, (n + 1, 1))
    for d in np.unique(deck):
        ix = np.flatnonzero(deck == d)
        labels[1:, ix] = rng.permuted(labels[1:, ix], axis=1)
    return labels


def fold(train, test, y, z):
    # Solve fixed ridge in trial space once for the observed and shuffled one-hot labels.
    scaler = StandardScaler().fit(train)
    a = scaler.transform(train)
    b = scaler.transform(test)
    gram = a @ a.T / a.shape[1]
    weights = np.linalg.solve(gram + np.eye(len(a)), a @ b.T / a.shape[1]).T
    coding = np.eye(4)[y]
    target = coding - coding.mean(axis=1, keepdims=True)
    scores = weights @ target
    predictions = scores.argmax(axis=2)
    held = np.eye(4)[z]
    hits = held * (predictions == z)[:, :, None]
    accuracy = (hits.sum(axis=1) / held.sum(axis=1)).mean(axis=1)
    return accuracy, predictions[0]


def decode(patterns, labels, decks, n=SHUFFLES, seed=901):
    rng = np.random.default_rng(seed)
    check(all(np.array_equal(np.unique(y), np.arange(4)) for y in labels), "Missing identity")
    draws = [shuffle_labels(y, d, rng, n) for y, d in zip(labels, decks, strict=True)]
    x = [a - a.mean(axis=1, keepdims=True) for a in patterns]
    forward, pred2 = fold(x[0], x[1], draws[0], draws[1])
    reverse, pred1 = fold(x[1], x[0], draws[1], draws[0])
    averaged = (forward + reverse) / 2
    null = averaged[1:]
    levels = np.stack(
        [[a[y == k].mean(axis=0) for k in range(4)] for a, y in zip(patterns, labels, strict=True)]
    )
    check(np.isfinite(averaged).all(), "Invalid accuracy")
    return dict(
        test_2=forward[0],
        test_1=reverse[0],
        balanced=averaged[0],
        null_mean=null.mean(),
        null_p95=np.percentile(null, 95),
        tail_fraction=(1 + (null >= averaged[0]).sum()) / (n + 1),
        **metrics(levels),
    ), [pred1, pred2]


def trial_rows(path, expected):
    rows = pd.read_csv(path, sep="\t")
    check(
        len(rows) == len(expected)
        and np.array_equal(rows.pe, np.arange(1, len(rows) + 1))
        and all(np.array_equal(rows[k], expected[k]) for k in ("trial", "run", "scan", "beta_row"))
        and np.allclose(rows.onset, expected.onset, rtol=0, atol=1e-5),
        "Trial mismatch",
    )
    return rows


def read_patterns(batch, sub, task, root):
    check(eligibility(batch / "jobs" / sub) == "ready", "Held preprocessing")
    events = batch / "first-level/results" / sub / f"{task}_events.tsv"
    table = pd.read_csv(events, sep="\t", dtype={"outcome": str})
    alphabet = np.array(list(TASKS[task]))
    check(
        table.outcome.isin(alphabet).all() and table.deck.isin([1, 2, 3]).all(), "Wrong task labels"
    )
    masks = np.load(root / "masks.npz")
    union = masks["pole"] | masks["V1V2"]
    selected = np.ones(int(union.sum()), dtype=bool)
    images = []
    labels = []
    decks = []
    means = []
    for r in (1, 2):
        f = batch / "feat-lsa" / sub / f"{task}_{r}.feat"
        record = json.loads((f / "checked.json").read_text())
        ev = table.loc[table.run == r]
        check(
            (record["subject"], record["task"], record["run"], record["trials"])
            == (sub, task, r, len(ev)),
            "FEAT marker mismatch",
        )
        rows = trial_rows(f / "trials.tsv", ev)
        labels.append(np.array([TASKS[task].index(z) for z in ev.outcome]))
        decks.append(ev.deck.to_numpy())
        ref = nib.load(f / "mask.nii.gz")
        check(
            ref.shape == union.shape and np.allclose(ref.affine, masks["affine"]), "Unexpected grid"
        )
        mean = voxels(f / "mean_func.nii.gz", ref)[union]
        sigma = voxels(f / "stats/sigmasquareds.nii.gz", ref)[union]
        selected &= (ref.get_fdata()[union] > 0) & (mean > 0) & (sigma > 0)
        means.append(mean)
        images.append(
            np.stack([voxels(f / "stats" / f"pe{k}.nii.gz", ref)[union] for k in rows.pe])
        )
    patterns = {}
    for name in REGIONS:
        use = selected & masks[name][union]
        patterns[name] = [100 * a[:, use] / m[use] for a, m in zip(images, means, strict=True)]
    return table, labels, decks, patterns


def analyze(batch, sub, task, root, out):
    table, labels, decks, patterns = read_patterns(batch, sub, task, root)
    alphabet = np.array(list(TASKS[task]))
    results = []
    pred = table[["run", "scan", "trial", "beta_row", "outcome", "deck"]].copy()
    check(
        np.array_equal(pred.run, np.repeat([1, 2], [len(y) for y in labels])),
        "Unexpected row order",
    )
    for name, data in patterns.items():
        row = dict(
            subject=sub, task=task, region=name, features=data[0].shape[1], trials=len(table)
        )
        if not row["features"]:
            row["status"] = "no_voxels"
        elif any(len(np.unique(y)) != 4 for y in labels):
            row["status"] = "missing_identity"
        else:
            scores, guesses = decode(data, labels, decks)
            row.update(status="complete", **scores)
            pred[name] = alphabet[np.concatenate(guesses)]
        results.append(row)
    save_table(out / "predictions.tsv", pred)
    save_table(out / "scores.tsv", pd.DataFrame(results))


def publish(dest, func, *args):
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        func(*args, stage)
        stage.rename(dest)


def ready(batch, sub, task):
    job = batch / "jobs" / sub
    state = json.loads((job / "status.json").read_text())
    if state["step"] != "complete":
        return False
    if state["review"] and (
        not (job / "roi_eligibility.json").exists() or eligibility(job) != "ready"
    ):
        return False
    return all(
        (batch / "feat-lsa" / sub / f"{task}_{i}.feat/checked.json").is_file() for i in [1, 2]
    )


def follow(batch, watch):
    root = batch / "visual-control"
    root.mkdir(mode=0o700, exist_ok=True)
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(subjects) == len(set(subjects)) == 19, "Cohort mismatch")
    atlases = load_atlases()
    failed = set()
    deadline = time.monotonic() + 96 * 3600
    with (root / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            ended = (batch / "feat-lsa/logs/cohort.exit").exists() or time.monotonic() >= deadline
            coverage_files = []
            scores = []
            for sub in subjects:
                job = batch / "jobs" / sub
                dest = root / sub
                marker = job / "logs/pilot.exit"
                if not marker.exists() or marker.read_text().strip() != "0":
                    continue
                for key in ("coverage", *TASKS):
                    if (sub, key) in failed:
                        continue
                    try:
                        if key == "coverage":
                            if not dest.exists():
                                print(time.ctime(), sub, key, flush=True)
                                publish(dest, coverage, batch, sub, atlases)
                            coverage_files.append(pd.read_csv(dest / "coverage.tsv", sep="\t"))
                        elif dest.exists() and ready(batch, sub, key):
                            if not (dest / key).exists():
                                print(time.ctime(), sub, key, flush=True)
                                publish(dest / key, analyze, batch, sub, key, dest)
                            scores.append(pd.read_csv(dest / key / "scores.tsv", sep="\t"))
                    except Exception:
                        traceback.print_exc()
                        failed.add((sub, key))
            for path, tables in [("coverage", coverage_files), ("scores", scores)]:
                if tables:
                    save_table(root / (path + ".tsv"), pd.concat(tables, ignore_index=True))
            if not watch or ended:
                print(
                    time.ctime(), "finished", len(coverage_files), len(scores), failed, flush=True
                )
                return int(bool(failed))
            time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--watch", action="store_true")
    raise SystemExit(follow(**vars(parser.parse_args())))
