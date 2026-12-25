"""Conventional ROI feedback models using fixed designs and common AR(1) per ROI."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from manuscript_stats import tsv
from feedback import check
from pilot import responses
from prepare import js
from recovery import fixed_gls
from study import A, ICT, REGS, KEYS, roots, roster, put, infer, adjust


def centered(u):
    return u - u.mean(0)


def zscore(x):
    return centered(x) / x.std(0)


def fit(x, y):
    design = np.column_stack([x, np.ones(len(x))])
    check(np.linalg.matrix_rank(design) == design.shape[1], "Rank failure")
    op, e, ar, filt, _ = fixed_gls(x, y[:, None])
    return op @ y, ar, np.linalg.cond(filt @ design), op


def person(s):
    o, w, g, h = roots()
    out = o / "people" / s
    f = w / "cache" / s
    grid = np.load(f / "regions.npz")
    meta = {r["key"]: r for r in js(f / "done.json")}
    pair = s in roster()[1]
    shared = (
        np.load(out / "card_1.npz")["shared"]
        if pair
        else np.ones(len(grid["xyz"]), bool)
    )
    tab = tsv(o / "trials.tsv")
    summaries = []
    behavior = []
    diagnostics = []
    for task, i in KEYS + ([("card", 1), ("card", 2)] if pair else []):
        key = f"{task}_{i}"
        if task == "card":
            d = tsv(g / "film24" / s / f"{key}.feat/trials.tsv")
            ar = np.load(out / (key + ".npz"))
            x, y, maps, start = [ar[k] for k in ("x", "y", "maps", "start")]
            choice = d.ishigh
            targets = {"sign": d.outcome - 2}
            levels = d.outcome
        else:
            d = tab[(tab.subject == s) & (tab.task == task) & (tab.run == i)].copy()
            ar = np.load(f / (key + "_fit.npz"))
            x, y, start = ar["x"], ar["y"][:, shared], meta[key]["start"]
            maps = np.load(f / (key + "_24.npy"))[:, shared]
            choice = d.deck
            targets = (
                {"points": d.points}
                if task == A
                else {"U": d.shift_pp, "S": d.surprise_bits, "P": d.programmed}
            )
            levels = d.points if task == A else np.rint(d.programmed * 10)
        times = 2 * np.arange(len(x)) + float(start)
        decisions = responses(times, d.choice_onset, d.choice_duration)
        n = len(d)
        fb = x[:, :n]
        np.testing.assert_allclose(
            fb, centered(responses(times, d.onset, d.duration)), atol=1e-6
        )
        extra = zscore(
            decisions @ pd.get_dummies(choice, drop_first=True, dtype=float).values
        )
        nuisance = np.column_stack([x[:, n:], extra])
        full = np.column_stack([fb, nuisance])
        trial_design = np.column_stack([fb, x[:, n + 1 :], centered(decisions)])
        complete = np.linalg.matrix_rank(trial_design) == trial_design.shape[1]
        lag = np.diff(d.trial.values) == 1
        overlap = np.corrcoef(fb.T, decisions.T)[:n, n:].diagonal(1)[lag]
        gap = (d.choice_onset.values[1:] - d.onset.values[:-1])[lag]
        for roi in REGS:
            m = grid[roi][shared]
            signal = y[:, m].mean(1).astype(float)
            coefs = dict(mean=fit(np.column_stack([fb.sum(1), nuisance]), signal)[0][0])
            for name, v in targets.items():
                vals = v.to_numpy(float)
                design = np.column_stack([fb.sum(1), fb @ centered(vals), nuisance])
                b, rho, cond, _ = fit(design, signal)
                coefs[name] = b[1]
                coefs[name + "_sd"] = b[1] * vals.std()
                coefs[name + "_film"] = np.polyfit(vals, maps[:, m].mean(1), 1)[0]
            one = pd.get_dummies(levels, dtype=float)
            b = fit(np.column_stack([fb @ one.values, nuisance]), signal)[0]
            for j, k in enumerate(one.columns):
                coefs[f"level{int(k)}"] = b[j]
            if task == "card":
                coefs["gain-loss"] = coefs["level3"] - coefs["level1"]
            for k, v in coefs.items():
                summaries.append(
                    dict(subject=s, roi=roi, task=task, run=i, term=k, value=v)
                )
            if roi == "ventral":
                b0, _, _, op = fit(x, signal)
                b, _, _, _ = fit(full, signal)
                lagbias = np.diag(op[:n] @ decisions, 1)[lag]
                diagnostics.append(
                    dict(
                        subject=s,
                        task=task,
                        run=i,
                        condition=cond,
                        rho=rho,
                        corr_neighbor=overlap.mean(),
                        abs_neighbor=np.abs(overlap).mean(),
                        next_choice_projection=np.mean(abs(lagbias)),
                        gap=gap.mean(),
                        minimum_gap=gap.min(),
                        all_decisions=complete,
                        trial_r=np.corrcoef(b[:n], b0[:n])[0, 1],
                    )
                )
                if task != "card" and pair:
                    axis = np.load(out / "axis.npy")
                    d["pattern"] = zscore(maps[:, m] @ axis)
                    b = fit(trial_design if complete else full, y[:, m] @ axis)[0]
                    d["decision_adjusted"] = zscore(b[:n])
            if task != "card" and roi in ("ventral", "anterior"):
                d[roi] = zscore(maps[:, m].mean(1))
        if task != "card":
            behavior.append(d)
    return summaries, pd.concat(behavior), diagnostics


def main():
    o, *_ = roots()
    ids, pair = roster()
    with ProcessPoolExecutor(6) as pool:
        summaries, choices, diag = zip(*pool.map(person, ids))
    pd.concat(choices).to_csv(o / "choice.tsv", sep="\t", index=False)
    q = pd.DataFrame(sum(diag, []))
    q.to_csv(o / "design_qc.tsv", index=False, sep="\t")
    put(
        "overlap",
        q.drop(columns=["subject", "run"])
        .groupby("task")
        .agg(["min", "mean", "max"])
        .stack(level=0, future_stack=True)
        .reset_index(),
    )
    data = pd.DataFrame(sum(summaries, []))
    data.to_csv(o / "betas.tsv", index=False, sep="\t")
    records = []
    conj = []
    for cohort, group in [("main", ids), ("paired", pair)]:
        d = data[data.subject.isin(group)]
        for roi, r in d.groupby("roi"):
            table = r.pivot_table(
                index="subject", columns=["task", "term"], values="value"
            ).loc[group]
            for (task, term), a in table.items():
                if task == "card" and cohort == "main":
                    continue
                if a.isna().any():
                    check(term.startswith("level"), "Missing coefficient")
                    a = a.dropna()
                records.append(
                    dict(cohort=cohort, roi=roi, task=task, term=term, **infer(a))
                )
            for v in ("U", "S", "P"):
                a, b = table[A, "points_sd"], table[ICT, v + "_sd"]
                records.append(
                    dict(cohort=cohort, roi=roi, task="ACT-ICT", term=v, **infer(a - b))
                )
            for k, cols in [
                ("feedback", [(A, "mean"), (ICT, "mean")]),
                ("slopes", [(A, "points_sd"), (ICT, "U_sd")]),
            ]:
                effects = [infer(table[c]) for c in cols]
                conj.append(
                    dict(
                        cohort=cohort,
                        roi=roi,
                        term=k,
                        n=len(group),
                        act=effects[0]["mean"],
                        ict=effects[1]["mean"],
                        p=max(v["positive_p"] for v in effects),
                    )
                )
    put("glm", adjust(records, ["cohort", "task", "term"]))
    put("conjunction", adjust(conj, ["cohort", "term"]))
    print("ROI GLMs complete", len(data))


if __name__ == "__main__":
    main()
