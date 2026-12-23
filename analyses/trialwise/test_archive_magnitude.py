import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_rel

from archive_magnitude import summarize, unit_contrasts


def test_archival_units_and_paired_statistic():
    matrix = np.eye(4, 6)
    unit_contrasts(matrix)
    with pytest.raises(ValueError, match="coefficients"):
        unit_contrasts(matrix[::-1])
    frame = pd.DataFrame(
        dict(
            subject=list("abcd"),
            roi="example",
            image="z",
            letters="labels",
            points=[0.1, 0.5, -0.6, 0.7],
            informative=[-0.4, 0.3, -0.7, 0.15],
        )
    )
    result = summarize(frame).iloc[0]
    assert result.paired_t == pytest.approx(ttest_rel(frame.points, frame.informative).statistic)
    assert result.paired_t != pytest.approx(result.unpaired_t)
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(pd.concat([frame, frame]))
