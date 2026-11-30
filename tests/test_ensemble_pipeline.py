"""Unit tests for the analysis functions. Run them with:  python -m pytest -q"""
import pandas as pd
import pytest

from ensemble_pipeline import data_misfit, drop_failed, industry_percentiles


def test_industry_percentiles_match_hand_calculation():
    # One date and five realisations. Sorted values: 90, 100, 110, 120, 130.
    wide = pd.DataFrame([[100.0, 120.0, 90.0, 110.0, 130.0]],
                        index=pd.to_datetime(["2024-01-01"]))
    stats = industry_percentiles(wide)
    assert stats["P90"].iloc[0] == pytest.approx(94.0)   # 10th percentile
    assert stats["P50"].iloc[0] == pytest.approx(110.0)
    assert stats["P10"].iloc[0] == pytest.approx(126.0)  # 90th percentile


def test_misfit_is_zero_for_a_perfect_match_and_correct_otherwise():
    dates = pd.to_datetime(["2024-01-01", "2024-02-01"])
    obs = pd.DataFrame({"value": [100.0, 80.0], "std": [5.0, 4.0]}, index=dates)
    wide = pd.DataFrame({0: [100.0, 80.0], 1: [105.0, 72.0]}, index=dates)
    misfit = data_misfit(wide, obs)
    assert misfit[0] == pytest.approx(0.0)
    # ((100 - 105) / 5)^2 + ((80 - 72) / 4)^2 = 1 + 4 = 5
    assert misfit[1] == pytest.approx(5.0)


def test_drop_failed_removes_only_realisations_with_missing_values():
    long_df = pd.DataFrame({"realization": [0, 0, 1, 1],
                            "date": pd.to_datetime(["2024-01-01", "2024-02-01"] * 2),
                            "value": [1.0, 2.0, 3.0, None]})
    cleaned, failed = drop_failed(long_df)
    assert failed == [1]
    assert cleaned["realization"].unique().tolist() == [0]
