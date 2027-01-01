"""Compose editable journal panels from externally supplied aggregate records."""

from math import isfinite
from figures import (
    Canvas,
    INK,
    DARK,
    LIGHT,
    POINT,
    LETTER,
    PROB,
    UPDATE,
    axis,
    bounds,
    forest,
    one,
    ROI,
)

REGIONS = ["VS", "DS", "AH", "PH", "V1/V2"]


def panel(c, x, y, letter, title):
    c.panel(x, y, letter)
    c.text(x + 20, y - 1.5, title, 10.5, "start", True)


def vertical(c, x, top, width, height, domain, ticks, label):
    base = top + height
    scale = axis(base, -height, *domain)
    c.line(x, top, x, base)
    c.line(x, base, x + width, base)
    if domain[0] < 0 < domain[1]:
        c.el(
            "line",
            x1=x,
            x2=x + width,
            y1=scale(0),
            y2=scale(0),
            stroke="#737373",
            stroke_width=0.65,
            stroke_dasharray="3 2",
        )
    for tick in ticks:
        y = scale(tick)
        c.line(x - 3, y, x, y)
        c.text(x - 5, y + 3, f"{tick:g}".replace("-", "−"), 8.6, "end")
    c.text(x - 35, top + height / 2, label, 9.4, rot=-90)
    return scale


def choice_panel(rows, schedule, cohort, palette):
    c = Canvas(345)

    def arrow(x, y):
        c.line(x, y, x + 15, y)
        for i in (-1, 1):
            c.line(x + 11, y + i * 3, x + 15, y)

    for j, (game, style, goal, again) in enumerate(
        [
            ("points", POINT, "Earn points to enter the bonus game", "Repeat Deck 1"),
            (
                "letters",
                LETTER,
                "Learn which letters each deck contains",
                "Switch to Deck 3",
            ),
        ]
    ):
        x = 3 + j * 255
        panel(c, x, 15, "AB"[j], game.capitalize())
        c.text(x + 20, 29, goal, 9.3, "start")
        spec = schedule[game]

        def deck(mid, pick):
            for k, col in enumerate(palette[game]):
                left = mid + (k - 1) * 15 - 5.7
                c.el(
                    "rect",
                    x=left,
                    y=55,
                    width=11.4,
                    height=17,
                    stroke=INK,
                    stroke_width=0.6,
                    fill=col,
                )
                if k == pick:
                    c.el(
                        "rect",
                        x=left - 1.8,
                        y=53.2,
                        width=15,
                        height=20.6,
                        stroke=INK,
                        stroke_width=1.4,
                        fill="none",
                    )

        for pos, head, timing in zip(
            [25, 77, 121, 165, 220],
            ["Choice", "Delay", "Feedback", "Interval", "Next choice"],
            [*schedule["timing"], ""],
            strict=True,
        ):
            c.text(x + pos, 45, head, 8.7)
            c.text(x + pos, 88, timing, 8.6)
        for mid in (77, 165):
            c.text(x + mid, 67.5, "+", 13, bold=True)
        for p in (50, 90, 137, 178):
            arrow(x + p, 64)
        deck(x + 25, 0)
        deck(x + 220, 2 * j)
        c.text(x + 220, 88, again, 8.1)
        c.el("circle", cx=x + 121, cy=64, r=11.5, fill=INK)
        c.text(x + 121, 68, spec["example"], 12, bold=True)
        c.layer[-1].set("fill", "white")
        for i, t in enumerate(["Deck", *spec["outcomes"]]):
            c.text(x + 31 + i * 47, 108, t, 9.1, bold=True)
        c.line(x + 9, 112, x + 241, 112)
        for i, ps in enumerate(spec["probabilities"]):
            if len(ps) != 4 or sum(ps) != 100:
                raise ValueError("Invalid schedule")
            for k, t in enumerate([str(i + 1), *[f"{z}%" for z in ps]]):
                c.text(x + 31 + k * 47, 123 + 12 * i, t, 9)
        c.text(
            x + 125,
            162,
            [
                "Each deck averages 2.5 points.",
                "Bonus game    Which has more Ds, Deck 1 or 3?",
            ][j],
            8.6,
        )
        panel(
            c, x, 186, "CD"[j], ["After a point outcome", "After a letter outcome"][j]
        )
        scale = vertical(
            c,
            x + 41,
            198,
            192,
            99,
            (0, 0.6),
            [0, 0.2, 0.4, 0.6],
            "Probability of repeating",
        )
        c.text(x + 40, 324, "Pairs", 8.8, "end")
        for k, t in enumerate(range(1, 5)):
            r = one(rows, cohort=cohort, spec="schedule", game=game, level=t)
            xx = x + 65 + 48 * k
            y, a, b = map(scale, bounds(r, ("predicted", "low", "high")))
            c.error(xx, y, a, b, style, True)
            c.line(xx, 297, xx, 300)
            c.text(xx, 310, t if not j else f"{t * 10}%")
            c.text(xx, 324, r["pairs"], 8.8)
        c.text(
            x + 137,
            341,
            ["Points received", "Letter probability in the chosen deck"][j],
            9.6,
        )
    return c


def response_panel(feedback, glm, cohort, motion, subset):
    c = Canvas(354)
    for j, (title, metrics, labels, styles, domain, ticks, unit) in enumerate(
        [
            (
                "Mean feedback response",
                ("act", "ict"),
                ("Points", "Letters"),
                (POINT, LETTER),
                (-0.55, 1.07),
                [-0.5, 0, 0.5, 1],
                "Feedback coefficient (% signal)",
            ),
            (
                "Separation across runs",
                ("shrink_centered_task", "matched"),
                ("All trials", "Matched counts"),
                (DARK, LIGHT),
                (-0.075, 0.18),
                [-0.05, 0, 0.05, 0.1, 0.15],
                "Crossvalidated distance per voxel",
            ),
        ]
    ):
        x = 3 + 255 * j
        panel(c, x, 15, "AB"[j], title)
        for i, t in enumerate(labels):
            c.key(x + 59 + i * 84, 30, styles[i], t)
        forest(
            c,
            x + 39,
            200,
            41,
            144,
            domain,
            ticks,
            unit,
            REGIONS,
            [
                [
                    one(feedback, group=cohort, model=motion, roi=r, metric=m)
                    for m in metrics
                ]
                for r in ROI
            ],
            styles,
        )
    panel(c, 3, 198, "C", "Ventral striatum by outcome level")
    panel(c, 258, 198, "D", "Ventral striatal slope differences")

    def pick(task, term):
        return one(glm, cohort=subset, roi="ventral", task=task, term=term)

    scale = vertical(
        c, 44, 224, 199, 94, (-0.45, 1.04), [-0.4, 0, 0.4, 0.8], "BOLD response (%)"
    )
    for j, (name, style) in enumerate(
        zip(("affective", "informative"), (POINT, LETTER), strict=True)
    ):
        c.key(62 + 86 * j, 212, style, ["Points", "Letters"][j])
        for i in range(1, 5):
            x = 19.5 + 49.75 * i
            y, a, b = map(scale, bounds(pick(name, "level" + str(i))))
            c.error(x + 10 * j - 5, y, a, b, style, True)
            if not j:
                c.line(x, 318, x, 321)
                c.text(x, 332, f"{i} / {i * 10}%", 8.7)
    c.text(143, 348, "Points / letter probability", 9.6)
    forest(
        c,
        337,
        164,
        213,
        318,
        (-0.16, 0.47),
        [-0.1, 0, 0.1, 0.2, 0.3, 0.4],
        "Points minus letter slope (% per SD)",
        ["Probability", "Surprise", "Revision"],
        [[pick("ACT-ICT", t)] for t in "PSU"],
        [DARK],
    )
    return c


def feedback_products(c, products, cohort, motion):
    panel(c, 258, 112, "C", "Mean feedback patterns across runs")
    styles = [POINT, LETTER, PROB]
    pairs = ["Points–points", "Letters–letters", "Points–letters"]
    for pos, symbol, label in zip([268, 351, 434], styles, pairs, strict=True):
        c.key(pos, 129, symbol, label)
    main = axis(238, -96, -0.04, 0.09)
    visual = axis(238, -96, -0.24, 0.54)
    left, right = 285, 435
    ref_l, ref_r = 446, 482
    c.el("rect", x=ref_l, y=142, width=ref_r - ref_l, height=96, fill="#F2F3F5")

    def marks(a, b, s, ticks, side):
        x = a if side == -1 else b
        c.line(x, 142, x, 238)
        c.line(a, 238, b, 238)
        c.el(
            "line",
            x1=a,
            x2=b,
            y1=s(0),
            y2=s(0),
            stroke="#737373",
            stroke_width=0.65,
            stroke_dasharray="3 2",
        )
        for v in ticks:
            y = s(v)
            c.line(x, y, x + side * 3, y)
            c.text(
                x + side * 5,
                y + 3,
                ("%g" % v).replace("-", "−"),
                8.5,
                "end" if side == -1 else "start",
            )

    marks(left, right, main, [-0.04, 0, 0.04, 0.08], -1)
    marks(ref_l, ref_r, visual, [-0.2, 0, 0.2, 0.4], 1)

    n = set()
    for i, roi in enumerate(REGIONS):
        x = (left + (i + 0.5) * (right - left) / 4) if i < 4 else (ref_l + ref_r) / 2
        s = main if i < 4 else visual
        c.text(x, 251, roi, 9)
        for j, (setting, style) in enumerate(
            zip(["ACT", "ICT", "shared"], styles, strict=True)
        ):
            row = one(
                products,
                group=cohort,
                model=motion,
                metric="shrink_centered_" + setting,
                roi=ROI[i],
            )
            n.add(row["n"])
            xx = x + (j - 1) * 9.4
            y, yl, yh = map(s, bounds(row))
            c.error(xx, y, yl, yh, style, True)
    if len(n) != 1:
        raise ValueError("Inconsistent sample sizes across regions")
    c.text(385, 267, "Noise-normalized product per voxel", 9.4, bold=True)


def run_panel(rows, cohort, motion, products=None):
    c = Canvas(272)
    panel(c, 3, 15, "A", "Which runs contribute to a within-game correlation?")
    for j, title in enumerate(["Pooled maps", "Independent maps"]):
        x = 3 + j * 255
        c.text(x + 125, 34, title, 9.6, bold=True)
        for k in range(2):
            xx = x + 63 + 125 * k
            c.text(xx, 49, f"{1 + 2 * k} point" + ("s" if k else ""), 9)
            for i in range(2):
                left = xx - 45 + i * 47
                use = not j or i == k
                c.el(
                    "rect",
                    x=left,
                    y=55,
                    width=43,
                    height=17,
                    fill="#D7E8F0" if use else "white",
                    stroke=INK if use else "#B8B8B8",
                    stroke_width=0.65,
                )
                c.text(left + 21.5, 66.5, f"Run {i + 1}" if use else "–", 8.9, bold=use)
        c.line(x + 113, 63, x + 138, 63)
        for a, sign in [(113, 1), (138, -1)]:
            for s in (-1, 1):
                c.line(x + a, 63, x + a + sign * 4, 63 + s * 3)
        c.text(
            x + 125,
            87,
            [
                "Both maps include both point runs.",
                "Each map uses a different point run.",
            ][j],
            9,
        )

    def get(region, metric):
        return one(
            rows,
            sample=cohort,
            model="programmed",
            terms=motion,
            mask="four_runs",
            region=region,
            metric=metric,
        )

    panel(c, 3, 112, "B", "Within-game advantage")
    c.key(49, 129, LIGHT, "Pooled")
    c.key(134, 129, (INK, "square"), "Independent")
    scale = vertical(
        c,
        45,
        142,
        197,
        96,
        (-0.04, 0.34),
        [0, 0.1, 0.2, 0.3],
        "Within − across games (Δr)",
    )
    for i, roi in enumerate(ROI):
        x = 64 + 39.5 * i
        for j, (label, style) in enumerate(
            [("pooled_D", LIGHT), ("independent_D", DARK)]
        ):
            xx = x - 6 + 12 * j
            y, a, b = map(scale, bounds(get(roi, label)))
            c.el(
                "rect",
                x=xx - 5,
                y=min(y, scale(0)),
                width=10,
                height=abs(y - scale(0)),
                fill=style[0],
            )
            c.line(xx, a, xx, b)
            for end in (a, b):
                c.line(xx - 2.8, end, xx + 2.8, end)
        c.text(x, 251, REGIONS[i], 9)
    c.text(144, 267, "Different levels", 9.4, bold=True)
    if products is not None:
        feedback_products(c, products, cohort, motion)
        return c
    panel(c, 258, 112, "C", "Does consistency rise with level?")
    c.key(314, 129, POINT, "Points")
    c.key(405, 129, LETTER, "Letters")
    trend = vertical(
        c,
        302,
        142,
        197,
        96,
        (-0.5, 0.5),
        [-0.5, -0.25, 0, 0.25, 0.5],
        "Correlation with level",
    )
    for i, roi in enumerate(ROI):
        x = 64 + 39.5 * i
        for j in range(2):
            xx = x - 6 + 12 * j
            yy, aa, bb = map(
                trend,
                bounds(
                    get(roi, "diagonal_trend_" + ("informative" if j else "affective"))
                ),
            )
            c.error(xx + 257, yy, aa, bb, [POINT, LETTER][j], True)
        c.text(x + 257, 251, REGIONS[i], 9)
    c.text(400, 267, "Same level across runs", 9.4, bold=True)
    return c


def alignment_panel(rows, letter, population):
    c = Canvas(268)
    panel(c, 3, 15, "A", "Alignment with point magnitude")
    panel(c, 248, 15, "B", "Regional difference in alignment")

    def select(roi, target, spec="both"):
        return one(rows, roi=roi, target=target, spec=spec)

    scale = vertical(
        c,
        45,
        65,
        163,
        150,
        (-0.11, 0.122),
        [-0.1, -0.05, 0, 0.05, 0.1],
        "Cross-game prediction (partial r)",
    )
    for j, (key, style, t) in enumerate(
        [
            ("P", PROB, "Programmed probability (P)"),
            ("U", UPDATE, "Modeled revision (U)"),
        ]
    ):
        c.key(51, 33 + j * 15, style, t)
        pts = []
        for i, roi in enumerate(["VS", "AH"]):
            x = 80 + 91 * i - 5 + j * 10
            y, a, b = map(scale, bounds(select(roi, key)))
            pts.append((x, y, a, b))
        c.line(*pts[0][:2], *pts[1][:2], style[0], 1.45)
        for x, y, a, b in pts:
            c.error(x, y, a, b, style, True)
    for i, (top, base) in enumerate(
        [("Ventral", "striatum (VS)"), ("Anterior", "hippocampus (AH)")]
    ):
        c.text(80 + i * 91, 229, top)
        c.text(80 + i * 91, 240, base)
    settings = [
        (["All run pairs"], bounds(select("regional", "P_minus_U"))),
        (
            ["Omit the final", "scan pair"],
            bounds(select("regional", "P_minus_U", "no_final")),
        ),
        (["Replace P with", "forecast Q"], bounds(select("regional", "Q_minus_U"))),
        (
            ["Adjust for same-deck", "letter counts"],
            bounds(
                one(letter, spec="cumulative"),
                ("regional_mean", "regional_low", "regional_high"),
            ),
        ),
        (
            ["Adjust for", "surprise"],
            bounds(
                one(
                    population,
                    roi="VS_minus_AH",
                    which="all",
                    spec="remove_S",
                    metric="T",
                )
            ),
        ),
    ]
    sx = axis(359, 144, -0.04, 0.35)
    c.el(
        "line",
        x1=sx(0),
        x2=sx(0),
        y1=27,
        y2=215,
        stroke="#737373",
        stroke_width=0.7,
        stroke_dasharray="3 2",
    )
    for i, (label, values) in enumerate(settings):
        y = 44 + i * 38
        for j, t in enumerate(label):
            c.text(353, y + 3 + (j - (len(label) - 1) / 2) * 10, t, 9, "end", i == 0)
        x, a, b = map(sx, values)
        c.error(x, y, a, b, (INK, "circle"), open_mark=i > 0)
    c.line(359, 215, 503, 215)
    for v in [0, 0.1, 0.2, 0.3]:
        c.line(sx(v), 215, sx(v), 218)
        c.text(sx(v), 229, f"{v:g}")
    c.text(431, 244, "(P − U) in VS minus AH", 9.6)
    c.text(
        255, 263, "Q is the forecast based on previous draws from the chosen deck.", 9.1
    )
    return c


def shade(value, limit=0.45):
    if not isfinite(value) or not -limit <= value <= limit:
        raise ValueError("Outside signed scale")
    colors = [
        (147, 63, 16),
        (223, 132, 68),
        (250, 249, 246),
        (87, 153, 173),
        (0, 77, 103),
    ]
    raw = 2 + 2 * value / limit
    i = min(int(raw), 3)
    return "#" + "".join(
        f"{round(a + (b - a) * (raw - i)):02x}"
        for a, b in zip(colors[i], colors[i + 1], strict=True)
    )


def matrices(rows):
    c = Canvas(522)
    names = [f"ACT {k}" for k in range(1, 5)] + [f"ICT {k}0%" for k in range(1, 5)]
    regions = [
        ("Ventral", "striatum"),
        ("Dorsal", "striatum"),
        ("Anterior", "hippocampus"),
        ("Posterior", "hippocampus"),
        ("Visual cortex", "(sampled)"),
    ]
    dx, dy = 20.2, 9.65
    for mode, x, head in [
        ("pooled", 116, "Pooled runs"),
        ("independent", 341, "Independent runs"),
    ]:
        c.group(mode)
        c.text(x + 4 * dx, 13, head, 11.5, bold=True)
        for j, t in enumerate(["ACT points", "ICT probability"]):
            c.text(x + dx * (2 + j * 4), 28, t, 8.6, bold=True)
            c.line(x + j * 4 * dx, 32, x + (j + 1) * 4 * dx - 1, 32)
        for i, key in enumerate(names):
            c.text(x + (i + 0.5) * dx, 43, key.split()[1], 8.3)
        for ri, region in enumerate(REGIONS):
            c.group(mode + "-" + str(ri))
            y = 48 + ri * 85
            if mode == "pooled":
                c.text(3, y + 24, region, 10, "start", True)
                for j, t in enumerate(regions[ri]):
                    c.text(3, y + 38 + j * 11, t, 8.9, "start")
            for j, t in enumerate(["ACT", "ICT"]):
                c.text(x - 27, y + (2 + 4 * j) * dy + 3, t, 8, "end", True)
            for i, row in enumerate(names):
                cy = y + i * dy
                c.text(x - 4, cy + 7.7, row.split()[1], 8, "end")
                for j, col in enumerate(names):
                    r = one(
                        rows,
                        Region=region,
                        Row=row,
                        Column=col,
                        **{"Run comparison": mode, "Letter coding": "programmed"},
                    )
                    v = float(r["Mean spatial r"])
                    left = x + j * dx
                    omit = i == j and mode == "pooled"
                    if omit and v != 1:
                        raise ValueError("Invalid self-correlation")
                    box = c.el(
                        "rect",
                        x=left,
                        y=cy,
                        width=dx,
                        height=dy,
                        stroke="#FFFFFF",
                        stroke_width=0.22,
                        fill="#D7D7D7" if omit else shade(v),
                    )
                    box.set("id", "cell-" + r["Key"])
                    if omit:
                        c.line(left, cy + dy, left + dx, cy, "#555555", 0.45)
                    else:
                        text = ("−" if v <= -0.005 else "") + f"{abs(v):.2f}"[1:]
                        c.text(left + 0.5 * dx, cy + 7.45, text, 7.85)
                        if abs(v) > 0.254:
                            c.layer[-1].set("fill", "white")
            for j in (0, 4, 8):
                c.line(x + j * dx, y, x + j * dx, y + dy * 8, INK, 0.45)
                c.line(x, y + j * dy, x + dx * 8, y + j * dy, INK, 0.45)
    c.group("scale")
    c.line(3, 476, 504, 476)
    c.text(3, 496, "Mean spatial r", 9.1, "start", True)
    for j in range(300):
        c.el(
            "rect",
            x=83 + j * 0.84,
            y=486,
            width=1.5,
            height=11,
            fill=shade(0.45 * (2 * j / 299 - 1)),
        )
    for j in range(7):
        c.text(
            83 + 42 * j,
            510,
            "0" if j == 3 else f"{(j - 3) * 0.15:.2f}".replace("-", "−"),
            8.6,
        )
    c.el("rect", x=359, y=486, width=20, height=11, fill="#D7D7D7")
    c.line(359, 497, 379, 486, "#555555", 0.5)
    c.text(385, 495, "Self-correlation (1)", 8.9, "start")
    return c
