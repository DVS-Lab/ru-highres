from itertools import product
import pytest

pytest.importorskip("resvg_py")
from panels import matrices, shade, REGIONS
from figures import axis


def synthetic():
    labels = [f"ACT {k}" for k in range(1, 5)] + [f"ICT {k}0%" for k in range(1, 5)]
    for i, (roi, mode, row, col) in enumerate(
        product(REGIONS, ("pooled", "independent"), labels, labels)
    ):
        correlation = (
            1 if mode == "pooled" and row == col else (0.11 if row < col else -0.12)
        )
        yield {
            "Key": str(i),
            "Region": roi,
            "Run comparison": mode,
            "Row": row,
            "Column": col,
            "Mean spatial r": str(correlation),
            "Letter coding": "programmed",
        }


def test_direction_and_self_correlations():
    page = matrices(list(synthetic())).svg
    cells = {x.get("id"): x for x in page.iter("rect") if x.get("id")}
    assert len(cells) == 640
    assert cells["cell-1"].get("fill") == shade(0.11)
    assert cells["cell-8"].get("fill") == shade(-0.12)
    assert cells["cell-0"].get("fill") != cells["cell-64"].get("fill")
    assert sum(x.text == "−.12" for x in page.iter("text")) == 5 * (28 + 36)


def test_incomplete_ambiguous_or_invalid():
    rows = list(synthetic())
    with pytest.raises(ValueError):
        matrices(rows[1:])
    with pytest.raises(ValueError):
        matrices([rows[0], *rows])
    rows[0]["Mean spatial r"] = "0"
    with pytest.raises(ValueError):
        matrices(rows)


def test_out_of_bounds():
    for val in (float("nan"), -10.0, 10.0):
        with pytest.raises(ValueError):
            shade(val)
        with pytest.raises(ValueError):
            axis(0, 10, -1, 1)(val)


def test_feedback_products():
    from panels import run_panel
    from figures import ROI

    def synthetic_row():
        return dict(mean="0.01", low="-0.01", high="0.02", n="8")

    rsa = [
        dict(
            sample="example",
            model="programmed",
            terms="12",
            mask="four_runs",
            region=r,
            metric=key,
            **synthetic_row(),
        )
        for r, key in product(ROI, ("pooled_D", "independent_D"))
    ]
    rows = [
        dict(
            group="example",
            model="12",
            metric="shrink_centered_" + condition,
            roi=r,
            **synthetic_row(),
        )
        for r, condition in product(ROI, ("ACT", "ICT", "shared"))
    ]
    c = run_panel(rsa, "example", "12", rows)
    assert len(c.svg.findall("g")) == 3
    assert "Points–letters" in list(c.svg.itertext())
    with pytest.raises(ValueError, match="one match"):
        run_panel(rsa, "example", "12", rows[:-1])
    rows[-1]["n"] = "9"
    with pytest.raises(ValueError, match="sample sizes"):
        run_panel(rsa, "example", "12", rows)
