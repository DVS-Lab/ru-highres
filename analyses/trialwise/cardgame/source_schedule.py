"""Use the same slot rotation in both sources and all participants."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from source_trials import load, projection_set, train, transfer, schedule
from source_order import setup, changes
from manuscript_stats import tsv
from study import put, infer


def shifted(labels, shift, signed_only):
    seq = np.array(labels, copy=True)
    keep = (seq != 2) if signed_only else np.ones(len(seq), bool)
    seq[keep] = np.roll(seq[keep], shift)
    return seq


def axis(d, x, seq, block=None):
    v = d.assign(outcome=seq[d.trial.to_numpy() - 1])
    use = v.outcome.ne(2)
    if block is not None:
        use &= ((v.trial - 1) // 9) != block
    return train(v[use], x[use])


def person(args):
    s, seq = args
    card, _, targets, _ = load(s)
    proj = projection_set(targets)
    vals = []
    checks = []
    for scheme, n in [("signed", sum(seq != 2)), ("full", len(seq)), ("block", 5)]:
        for i in range(n):
            labels = seq if scheme == "block" else shifted(seq, i, scheme == "signed")
            weights = np.stack(
                [axis(d, x, labels, i if scheme == "block" else None) for d, x in card]
            )
            t = changes(np.stack([transfer(b, proj) for b in weights]))
            vals.append(dict(subject=s, scheme=scheme, offset=i, **t))
            if i == 0 and scheme == "signed":
                for (p, x, y), (task, ev, _) in zip(proj, targets):
                    z = p @ x @ weights.T
                    checks.append(
                        dict(
                            subject=s,
                            task=task,
                            run=ev.run.iloc[0],
                            score_r=np.corrcoef(z.T)[0, 1],
                            sd1=z[:, 0].std(),
                            sd2=z[:, 1].std(),
                        )
                    )
    return vals, checks


def main():
    o, _, _, _, g, ids = setup()
    seq = schedule(ids, g)
    with ProcessPoolExecutor(5) as pool:
        v, b = zip(*pool.map(person, [(s, seq) for s in ids]))
    a = pd.DataFrame(sum(v, []))
    b = pd.DataFrame(sum(b, []))
    a.to_csv(o / "schedule.tsv", sep="\t", index=False)
    b.to_csv(o / "expression.tsv", sep="\t", index=False)
    ref = tsv(o / "paired.tsv").set_index("subject").loc[ids]
    tests = []
    blocks = []
    for scheme, metric in [
        (k, j) for k in ["signed", "full", "block"] for j in ["act", "ict", "contrast"]
    ]:
        w = (
            a[a.scheme == scheme]
            .pivot(index="subject", columns="offset", values=metric)
            .loc[ids]
        )
        if scheme == "block":
            for k, v in w.items():
                blocks.append(dict(drop=k + 1, metric=metric, **infer(v)))
            continue
        np.testing.assert_allclose(w[0], ref[metric], atol=1e-7)
        u = w.mean(0)
        npos = w.gt(0).sum(0)
        tests.append(
            dict(
                scheme=scheme,
                metric=metric,
                n_offsets=len(u),
                actual=u[0],
                center=u.mean(),
                minimum=u.min(),
                maximum=u.max(),
                rank_abs=sum(abs(u) >= abs(u[0]) - 1e-10),
                fraction_abs=np.mean(abs(u) >= abs(u[0]) - 1e-10),
                actual_up=npos[0],
                rank_sign=sum(abs(npos - len(w) / 2) >= abs(npos[0] - len(w) / 2)),
            )
        )
    put("rotations", tests)
    put("drop_blocks", blocks)
    rows = []
    for task, d in b.groupby("task"):
        q = d.groupby("subject").mean(numeric_only=True)
        for k, v in [("score_r", q.score_r), ("scale_change", q.sd2 - q.sd1)]:
            rows.append(dict(task=task, metric=k, **infer(v)))
    put("expression", rows)
    print("Checked common rotations and source-block deletion")


if __name__ == "__main__":
    main()
