"""Post hoc localization of the order contrast across physical run pairs."""

from itertools import combinations
import os
from pathlib import Path
import sys
import numpy as np
from feedback import check
from main_context import original, read_scores, assemble
from manuscript_stats import tsv
from study import infer, put
from transfer import REGS

PAIRS = [12, 23, 34, 14]


def allocations(g):
    idx = np.array(list(combinations(range(len(g)), int(g.sum()))))
    a = np.zeros((len(idx), len(g)))
    a[np.arange(len(idx))[:, None], idx] = 1
    return a / g.sum() - (1 - a) / (~g).sum()


def results(x, g, weights, meta):
    """Each column is one contrast; simultaneous diagnostic within that set."""
    x = np.asarray(x, float)
    check(x.shape[0] == len(g) and np.isfinite(x).all(), "Incomplete pairing")
    dist = weights @ x
    delta = x[g].mean(0) - x[~g].mean(0)
    bound = np.abs(dist).max(1)
    for k, tag in enumerate(meta):
        d = x[:, k]
        a, b = d[g], d[~g]
        gaps = np.r_[
            ((a.sum() - a) / (len(a) - 1) - b.mean()),
            (a.mean() - (b.sum() - b) / (len(b) - 1)),
        ]
        ra, rb = infer(a), infer(b)
        yield dict(
            **tag,
            n=len(g),
            ict_first=a.mean(),
            act_first=b.mean(),
            ict_low=ra["low"],
            ict_high=ra["high"],
            act_low=rb["low"],
            act_high=rb["high"],
            delta=delta[k],
            loo_min=gaps.min(),
            loo_max=gaps.max(),
            p=(abs(dist[:, k]) >= abs(delta[k]) - 1e-12).mean(),
            max_p=(bound >= abs(delta[k]) - 1e-12).mean(),
        )


def contrasts(v):
    other = (v.sum(1, keepdims=True) - v) / 3
    return dict(pair=v, others=other, interaction=v - other)


def localize(w, first, g, weights):
    q = read_scores(w, first)
    rows = []
    for m in ["VS", "VS_P", "VS_U", "AH", "D"]:
        for direction, f in [
            ("both", q),
            ("ACT", q[q.source == "ACT"]),
            ("ICT", q[q.source == "ICT"]),
        ]:
            wide = (
                f.groupby(["subject", "pair"])[m]
                .mean()
                .unstack()
                .loc[first.index, PAIRS]
            )
            for name, v in contrasts(wide.values).items():
                tags = [
                    dict(metric=m, direction=direction, spec=name, pair=k)
                    for k in PAIRS
                ]
                rows.extend(results(v, g, weights, tags))
    put("pairs", rows)
    raw = tsv(w / "folds.tsv")
    raw = raw[(raw.model == 24) & raw.subject.isin(first.index)]
    x = raw.merge(
        q[["subject", "source", "i", "j", "pair"]],
        on=["subject", "source", "i", "j"],
        validate="many_to_one",
    )
    check(len(x) == len(REGS) * len(q), "Region alignment")
    x["T"] = x.P - x.U
    rows = []
    for name, d in [("34", x[x.pair == 34]), ("others", x[x.pair != 34]), ("all", x)]:
        v = (
            d.groupby(["subject", "roi"])["T"]
            .mean()
            .unstack()
            .loc[first.index, list(REGS)]
        )
        for kind, data in [
            ("roi", v),
            ("VS_minus", v.ventral.to_numpy()[:, None] - v.drop(columns="ventral")),
        ]:
            tags = [dict(spec=name, contrast=kind, region=r) for r in data]
            rows.extend(results(data.values, g, weights, tags))
    put("pair_regions", rows)


def alternative(w, first, g, weights):
    ctx = Path(os.environ["CONTEXT"])
    main = read_scores(w, first)
    frames = {"original": main, "motion6": read_scores(w, first, 6)}
    for source in ["targets", "switch", "allruns"]:
        for k, f in tsv(ctx / f"{source}_folds.tsv").groupby("method"):
            if k == "base":
                for tag in ["net", "strict"]:
                    frames[tag] = assemble(
                        f.assign(P=f["P_" + tag], U=f["U_" + tag]), first
                    )
            else:
                frames[k] = assemble(f, first)
    rows = []
    for key, v in frames.items():
        wide = (
            v.groupby(["subject", "pair"])
            .VS.mean()
            .unstack()
            .loc[first.index, PAIRS]
            .values
        )
        rows.extend(results(wide, g, weights, [dict(spec=key, pair=k) for k in PAIRS]))
    put("pair_checks", rows)


if __name__ == "__main__":
    w, _, first = original()
    g = (~first).values
    job = {"localize": localize, "alternative": alternative}[sys.argv[1]]
    job(w, first, g, allocations(g))
