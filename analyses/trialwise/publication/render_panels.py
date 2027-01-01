"""Render a complete set of panels using aggregate releases outside the checkout."""

import argparse
import csv
from pathlib import Path
import json

from figures import verify, export, records
from panels import choice_panel, response_panel, run_panel, alignment_panel, matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in [
        "core",
        "reward",
        "context",
        "forecast",
        "cells",
        "schedule",
        "figures",
        "embed",
    ]:
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ["group", "motion", "subset", "behavior"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument(
        "--feedback-products",
        action="store_true",
        help="Show mean-centered feedback products in the run figure instead of trends",
    )
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path) and value.resolve().is_relative_to(
            Path(__file__).resolve().parents[3]
        ):
            parser.error("Keep inputs and outputs outside the repository: " + name)
    for release in (args.core, args.reward, args.context, args.forecast):
        verify(release)
    schedule = json.loads(args.schedule.read_text())

    def read(root, table):
        return records(root / "tables" / (table + ".tsv"))

    fits = list(args.reward.glob("cardgame-2*/tables/glm.tsv"))
    if len(fits) != 1:
        raise ValueError("Expected one set of conventional estimates")
    with args.cells.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    pages = {
        "01": choice_panel(
            read(args.core, "stay_margins"),
            schedule,
            args.behavior,
            schedule["palette"],
        ),
        "02": response_panel(
            read(args.core, "reward"),
            records(fits[0]),
            args.group,
            args.motion,
            args.subset,
        ),
        "03": run_panel(
            read(args.core, "rsa"),
            args.group,
            args.motion,
            read(args.core, "reward") if args.feedback_products else None,
        ),
        "04": alignment_panel(
            read(args.forecast, "transfer"),
            read(args.context, "letters"),
            read(args.context, "population"),
        ),
        "S1": matrices(data),
    }
    for key, panel in pages.items():
        export(panel, args.figures / f"Figure_{key}.svg", 600, args.embed)


if __name__ == "__main__":
    main()
