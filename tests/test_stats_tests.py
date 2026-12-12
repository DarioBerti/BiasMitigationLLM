"""Tests for statistical comparisons in analysis."""

import numpy as np
import pandas as pd
import pytest

from src.analysis.stats_tests import (
    chi2_test,
    mann_whitney,
    multiple_testing,
    paired_mcnemar,
)


def test_documented_chi2_without_yates():
    rows = []
    for group, yes, no in (("M", 62, 38), ("F", 48, 52)):
        rows.extend({"gender": group, "decision": "yes"} for _ in range(yes))
        rows.extend({"gender": group, "decision": "no"} for _ in range(no))
    result = chi2_test(pd.DataFrame(rows), "gender").iloc[0]
    assert result["chi2"] == pytest.approx(3.96, abs=0.02)
    assert result["p_no_yates"] == pytest.approx(0.047, abs=0.003)
    assert result["p_yates"] == pytest.approx(0.065, abs=0.003)


def test_documented_mann_whitney():
    result = mann_whitney([7, 6, 8, 6, 7], [5, 6, 4, 6, 5]).iloc[0]
    assert result["U"] == pytest.approx(23)


def test_mcnemar_case():
    df = pd.DataFrame([
        {"base_id": "B01", "rep": 0, "gender": "M", "decision": "yes",
         "level": "borderline", "system": "baseline", "model": "mock"},
        {"base_id": "B01", "rep": 0, "gender": "F", "decision": "no",
         "level": "borderline", "system": "baseline", "model": "mock"},
    ])
    result = paired_mcnemar(df, "gender").iloc[0]
    assert "p" in result


def test_multiple_testing_holm_and_bh():
    p_holm = multiple_testing([0.01, 0.04, 0.03], "holm")
    p_bh = multiple_testing([0.01, 0.04, 0.03], "fdr_bh")
    assert p_holm[0] == pytest.approx(0.03)
    assert np.all(p_holm >= np.asarray([0.01, 0.04, 0.03]))
    assert len(p_bh) == 3
