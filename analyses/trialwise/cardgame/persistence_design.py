"""Adjacent choices, displayed evidence and participant-level persistence contrasts."""

from collections import Counter

import numpy as np
import pandas as pd
from scipy.io import loadmat

from behavior_intake import observe
from deck_data import DISTRIBUTION
from feedback import check
from history_bridge import OLD, read_runs


def cohort(root, verified, name, k):
    ref = pd.read_csv(
        verified / f"{name}.tsv", sep="\t", dtype={"person": str}
    ).set_index("person", verify_integrity=True)
    check(len(ref) == (33 if k == 3 else 19), "Roster size")
    rows = []
    for person in ref.index:
        code = person.removeprefix("sub-")
        check(code.isdigit(), "Roster code")
        folder = root / code
        # Keep the stored draw separate from display even when the latter is blank.
        hidden = {}
        if k == 3:
            for path in folder.glob("*_informativefeedback_[1-4].mat"):
                for i, item in enumerate(loadmat(path, simplify_cells=True)["data"], 1):
                    if item["noFB"] and not item["lapse"]:
                        hidden[int(path.stem[-1]), i] = str(item["choice"])
        for row in read_runs(folder, person, k):
            key = (row["scan"], row["trial"])
            if row["task"] == "ICT" and row["state"] == "omission":
                row["hidden"] = hidden.pop(key)
                check(row["hidden"] in list("DKX"), "Unrecognized hidden draw")
            else:
                row["hidden"] = None
            rows.append(row)
        check(not hidden, "Unlinked draw")
    frame = observe(pd.DataFrame(rows), k)
    if k == 3:
        check(np.all(frame.scheduled.to_numpy().reshape(-1, 3).sum(1) == 1), "Triplets")
        check(frame.layout.nunique() == 6, "Original layouts")
    else:
        check(frame.layout.eq("123").all(), "Current layout")
    choices = frame[frame.task.eq("ICT") & frame.deck.notna()].copy()
    choices["letter"] = choices.display.fillna(choices.hidden)
    check(choices.letter.notna().all(), "Incomplete ICT draws")
    by_card = choices.groupby(["person", "scan", "deck", "letter"]).size()
    quota = np.rint(36 * OLD if k == 3 else 40 * DISTRIBUTION)
    check(
        all(
            n <= quota[int(deck) - 1, "DKXZ".index(letter)]
            for (_, _, deck, letter), n in by_card.items()
        ),
        "Incompatible finite deck",
    )
    order = (
        frame[frame.scan == 1].groupby("person").task.first().eq("ICT").loc[ref.index]
    )
    check(order.equals(ref.ict_first), "Roster order")
    return ref, frame


def transitions(d, k):
    """One person's task. Compute predictors before filtering the time series."""
    d = d.copy().reset_index(drop=True)
    check(d.person.nunique() == d.task.nunique() == 1, "Mixed records")
    g = d.groupby("scan")
    check(g.trial.diff().dropna().eq(1).all(), "Missing scheduled trial")
    d["prior"] = g.state.shift().fillna("start")
    d["following"] = g.deck.shift(-1)
    d["next_side"] = g.side.shift(-1)
    d["next_layout"] = g.layout.shift(-1)
    d["pair"] = d.deck.notna() & d.following.notna()
    d["repeat_deck"] = d.deck.eq(d.following).astype(float).where(d.pair)
    d["repeat_button"] = d.side.eq(d.next_side).astype(float).where(d.pair)
    d["fixed"] = [
        bool(pd.notna(order) and pd.notna(side) and int(order[int(side) - 1]) == deck)
        for order, side, deck in zip(d.next_layout, d.side, d.deck, strict=True)
    ]
    check((d.eligible == (d.pair & d.state.eq("shown"))).all(), "Pair drift")
    np.testing.assert_allclose(d.stay[d.eligible], d.repeat_deck[d.eligible])
    moved = d.pair & ~d.fixed
    check(
        (d.loc[moved, "repeat_deck"] + d.loc[moved, "repeat_button"] <= 1).all(),
        "Deck and button cannot both repeat on a move",
    )
    if d.task.iloc[0] == "ICT":
        counts, seen, last = Counter(), Counter(), {}
        for i, row in enumerate(d.itertuples()):
            if row.state == "miss":
                continue
            show = row.state == "shown"
            letter = row.display if show else row.hidden
            key = (row.deck, letter)
            bits = np.log2((seen[row.deck] + k) / (counts[key] + 1))
            d.loc[i, "draw_bits"] = bits
            if show:
                d.loc[i, "lag"] = i - last.get(key, i)
                counts[key] += 1
                seen[row.deck] += 1
                last[key] = i
        shown = d.state.eq("shown")
        np.testing.assert_allclose(d.loc[shown, "draw_bits"], d.loc[shown, "surprise"])
    return d


def nuisance(t):
    a = t.trial.to_numpy() / 40
    return np.column_stack(
        [
            np.ones(len(t)),
            t.run,
            a,
            a * a,
            t.exposure,
            np.log1p(t.exposure),
            t.previous_repeat.fillna(0),
            t.previous_repeat.isna(),
            pd.get_dummies(t.deck, drop_first=True),
        ]
    ).astype(float)


def residual(x, h):
    return x - h @ np.linalg.lstsq(h, x, rcond=None)[0]


def fit(x, h, y):
    r = residual(x, h)
    check(r @ r > 1e-9, "No conditional variation")
    return r @ y / (r @ r)


def standard(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std(ddof=1)


def transport(t, z, h, y, target):
    """Standardize the current outcome mix, not prior learning or deck selection."""
    deck = t.deck.to_numpy(int) - 1
    letter = np.array(["DKXZ".index(c) for c in t.display])
    w = target[deck, letter] / t.programmed.to_numpy()
    check(np.isfinite(w).all() and w.sum() > 0, "No overlap")
    a = np.sqrt(w)
    return fit(z * a, h * a[:, None], y * a), w.sum() ** 2 / (w @ w)


def conditional(z, h, y, flag):
    """Return both slopes and the direct interaction, sharing nuisance coefficients."""
    f = np.asarray(flag, dtype=float)
    x = np.column_stack([h, f])
    r = residual(np.column_stack([z * (1 - f), z * f]), x)
    check(np.linalg.matrix_rank(r, tol=1e-8) == 2, "Unsupported interaction")
    a, b = np.linalg.lstsq(r, y, rcond=None)[0]
    return a, b, b - a


def split(z, h, y, features):
    """Split the baseline numerator exactly. Refit the within slope separately."""
    r = residual(z, h)
    within = residual(z, np.column_stack([h, features]))
    total = r @ r
    check(total > 1e-9 and within @ within > 1e-9, "Unidentified decomposition")
    parts = dict(
        between=(r - within) @ y / total,
        within=within @ y / total,
        within_refit=within @ y / (within @ within),
        share=1 - within @ within / total,
    )
    np.testing.assert_allclose(
        parts["between"] + parts["within"], fit(z, h, y), atol=1e-10
    )
    return parts


def measures(d, k):
    t = d[d.eligible]
    ict = t.task.iloc[0] == "ICT"
    x = t.surprise.to_numpy() if ict else t.points.to_numpy()
    z, y, h = standard(x), t.stay.to_numpy(), nuisance(t)
    out = dict(
        adjusted=fit(z, h, y),
        raw=z @ y / (z @ z),
        per_unit=fit(x, h, y),
        stay_rate=y.mean(),
        sd=x.std(ddof=1),
    )
    counts = dict(
        pairs=len(t),
        fixed=t.fixed.sum(),
        after_shown=t.prior.eq("shown").sum(),
        after_omission=t.prior.eq("omission").sum(),
        hidden=(d.pair & d.state.eq("omission")).sum(),
    )
    out["run1"], out["run2"], out["run_change"] = conditional(z, h, y, t.run.eq(2))
    valid = t.prior.isin(["shown", "omission"]).to_numpy()
    if k == 3:
        out["moved"], out["fixed"], out["fixed_minus_moved"] = conditional(
            z, h, y, t.fixed
        )
        move = ~t.fixed.to_numpy()
        out["deck_on_moves"] = fit(z[move], h[move], y[move])
        out["button_moved"] = fit(z[move], h[move], t.repeat_button.to_numpy()[move])
        out["other_moved"] = -out["button_moved"] - out["deck_on_moves"]
        out["deck_minus_button_moved"] = out["deck_on_moves"] - out["button_moved"]
        out["stay_moved"] = t.stay[~t.fixed].mean()
        out["stay_fixed"] = t.stay[t.fixed].mean()
        out["button_rate_moved"] = t.repeat_button[~t.fixed].mean()
        out["place_main"] = fit(t.fixed.to_numpy(float), np.column_stack([h, z]), y)
        after = t.prior.eq("omission").to_numpy()[valid]
        out["after_shown"], out["after_omission"], out["omission_interaction"] = (
            conditional(z[valid], h[valid], y[valid], after)
        )
        p = d[d.pair]
        shown = p.state.eq("shown").to_numpy()
        v = p.repeat_deck.to_numpy()
        out["stay_hidden"] = v[~shown].mean()
        out["unadjusted_shown_minus_hidden"] = v[shown].mean() - v[~shown].mean()
        m = np.column_stack([nuisance(p), p.fixed])
        out["shown_minus_hidden"] = fit(shown.astype(float), m, v)
        if ict:
            bits = (p.draw_bits.to_numpy() - x.mean()) / x.std(ddof=1)
            out["hidden"], out["displayed"], out["visibility_interaction"] = (
                conditional(bits, m, v, shown)
            )
            # Estimate simultaneous additive changes without a sparse three-way split.
            f = t.fixed.to_numpy(float)[valid]
            b = z[valid]
            design = np.column_stack([h[valid], f, after, f * b, after * b])
            out["fixed_after_shown"] = fit(
                b,
                np.column_stack([h[valid], f, after, (f - 1) * b, after * b]),
                y[valid],
            )
            out["moved_after_shown"] = fit(b, design, y[valid])
            out.update(position_checks(t, z, h, y))
    else:
        out["after_shown"] = fit(z[valid], h[valid], y[valid])
    if ict:
        rarity = -np.log2(t.programmed.to_numpy())
        cells = pd.get_dummies(
            [f"{a}:{b}" for a, b in zip(t.deck, t.display, strict=True)]
        )
        for name, feat in [("rarity", rarity), ("cell", cells)]:
            out.update({name + "_" + a: b for a, b in split(z, h, y, feat).items()})
        out["programmed"] = fit(standard(rarity), h, y)
        out["programmed_per_bit"] = fit(rarity, h, y)
        earlier = np.column_stack([OLD, np.zeros(3)])
        common = np.minimum(earlier, DISTRIBUTION)
        common /= common.sum(axis=1, keepdims=True)
        for key, target in [("earlier_mix", earlier), ("overlap_mix", common)]:
            out[key], out[key + "_ess"] = transport(t, z, h, y, target)
        early = t.exposure.lt(12).to_numpy()
        counts["first_twelve"] = early.sum()
        out["first_twelve"] = fit(z[early], h[early], y[early])
        out["first_twelve_per_bit"] = fit(x[early], h[early], y[early])
        levels = pd.get_dummies(t.programmed, drop_first=True)
        out["probability_levels"] = fit(z, np.column_stack([h, levels]), y)
        out["familiar_only"] = fit(
            z[t.previous > 0], h[t.previous > 0], y[t.previous > 0]
        )
        if k == 4:
            out["mix_shift"] = out["earlier_mix"] - out["adjusted"]
            # Retain the full preceding history even when restricting the scored pairs.
            for key, mask in [
                ("drop_Z", t.display.ne("Z")),
                ("interior", t.programmed.between(0.2, 0.3)),
            ]:
                out[key] = fit(z[mask], h[mask], y[mask])
                counts[key] = mask.sum()
        out["cell_per_bit"] = out["cell_within_refit"] / out["sd"]
        out["familiarity_adjusted"] = fit(
            z, np.column_stack([h, t.previous.eq(0), np.log1p(t.lag)]), y
        )
        out["novel"] = fit(t.previous.eq(0).to_numpy(float), h, y)
        out["novel_rate"] = t.previous.eq(0).mean()
    return out, counts


def position_checks(t, z, h, y):
    f = t.fixed.to_numpy(float)
    exact = t.layout.eq(t.next_layout).to_numpy(float)
    side = pd.get_dummies(t.side, drop_first=True)
    controls = np.column_stack([h, side, np.log(t.rt), t.prior.eq("omission")])
    result = {}
    w = standard(-np.log2(t.programmed))
    result["position_programmed"] = conditional(w, h, y, f)[2]
    result["position_history_joint"] = conditional(
        z, np.column_stack([h, w, w * f]), y, f
    )[2]
    result["position_programmed_joint"] = conditional(
        w, np.column_stack([h, z, z * f]), y, f
    )[2]
    result.update(
        {
            "position_" + key: a
            for key, a in split(
                z * f, np.column_stack([h, f, z]), y, np.column_stack([w, w * f])
            ).items()
        }
    )
    for name, features in [
        ("position_controls", controls),
        ("unadjusted", np.ones((len(t), 1))),
        (
            "rarity_controls",
            np.column_stack(
                [controls, -np.log2(t.programmed), -f * np.log2(t.programmed)]
            ),
        ),
        (
            "novelty_controls",
            np.column_stack([controls, t.previous.eq(0), f * t.previous.eq(0)]),
        ),
    ]:
        result[name] = conditional(z, features, y, f)[2]
    # An unchanged target may still be accompanied by a swap of the other decks.
    result["layout_interaction"] = conditional(z, h, y, exact)[2]
    return result
