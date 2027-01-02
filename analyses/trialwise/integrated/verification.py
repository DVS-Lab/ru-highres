"""Cross-check existing adjusted mean discrimination and export only group rows."""

from pathlib import Path
import os
import numpy as np
from summaries import check_roster, save
from cohorts import groups
from manuscript_stats import tsv
from study import roots
from loso_scalar import score_scalar
import loso


def main():
    o, w, _, _ = roots()
    loso.OUT = Path(os.environ["V3"])
    ids = groups()["main"]
    old = tsv(loso.OUT / "export/adjusted_mean_auc.tsv")
    vs, ds = [
        score_scalar(list(loso.people(r, True)), "GL") for r in ("ventral", "dorsal")
    ]
    for key, v, ref in zip(
        ["ventral", "dorsal", "ventral-dorsal"], [vs, ds, vs - ds], [0.5, 0.5, 0]
    ):
        check = loso.jack(v, ref)
        match = old.query("roi==@key and model=='GL'").iloc[0]
        for k, val in check.items():
            np.testing.assert_allclose(val, match[k], atol=1e-9)
    save("historic_auc", old[old.roi.isin(["ventral", "dorsal", "ventral-dorsal"])])
    other = tsv(loso.OUT / "export/new_person.tsv")
    save(
        "historic_spatial",
        other.query(
            "feature=='pattern' and model=='GN' and bank=='GLS' and roi in ['ventral','dorsal','joint'] and term in ['points','auc','U','P','S']"
        ),
    )
    audit = tsv(w / "audit.tsv")
    coverage = tsv(w / "export/coverage.tsv").query("rule=='four'")
    check_roster(audit, coverage.query("group=='all21'"), ids)
    save("coverage", coverage.query("group in ['archive','screen19']"))
    a = audit.query("subject in @ids")
    assert a.fmb.all()
    clocks = tsv(Path(os.environ["GAP"]) / "clocks.tsv")
    save(
        "task_order",
        a.groupby(["scan", "task"])
        .agg(
            runs=("n", "size"),
            delivered=("n", "sum"),
            fd50=("fd50", "mean"),
            tr=("TR", "mean"),
        )
        .reset_index(),
    )
    print("clock metadata", list(clocks.columns))
    print("Verified adjusted AUC and screened roster")


if __name__ == "__main__":
    main()
