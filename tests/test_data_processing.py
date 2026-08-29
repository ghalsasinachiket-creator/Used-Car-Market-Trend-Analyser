"""
test_data_processing.py
Unit tests for the cleaning/feature-engineering pipeline. Run:

    pytest tests/ -v

These check the CONTRACT of data_processing.py (what must always be
true about its output), not just that it runs without crashing.
"""
import pandas as pd
import pytest

from src.data_processing import (
    drop_duplicates, engineer_features, flag_outliers, load_raw,
)


@pytest.fixture
def raw_df():
    return load_raw("data/raw/cardekho_raw.csv")


def test_no_duplicates_after_cleaning(raw_df):
    """The whole point of drop_duplicates() — verify it actually leaves
    zero duplicates, not just "fewer" duplicates."""
    cleaned = drop_duplicates(raw_df)
    assert cleaned.duplicated().sum() == 0


def test_engineered_columns_present(raw_df):
    """Guards against a typo'd or accidentally-removed column name —
    if any of these go missing, every downstream file would break with
    a confusing KeyError instead of a clear test failure here."""
    df = engineer_features(drop_duplicates(raw_df))
    for col in ["Car_Age", "Price_Drop_Ratio", "Kms_Per_Year", "Is_First_Owner"]:
        assert col in df.columns


def test_price_drop_ratio_bounded(raw_df):
    """Price_Drop_Ratio is meant to represent 0-100% depreciation — this
    catches a regression if the .clip(0, 1) in engineer_features() were
    ever accidentally removed."""
    df = engineer_features(drop_duplicates(raw_df))
    assert df["Price_Drop_Ratio"].between(0, 1).all()


def test_car_age_non_negative(raw_df):
    """A car can't be negative years old."""
    df = engineer_features(drop_duplicates(raw_df))
    assert (df["Car_Age"] >= 0).all()


def test_outlier_flag_is_boolean(raw_df):
    """Confirms the new column is actually True/False, not e.g. 0/1
    ints or strings."""
    df = flag_outliers(drop_duplicates(raw_df))
    assert df["Kms_Driven_outlier"].dtype == bool


def test_no_nulls_introduced(raw_df):
    """The raw data has zero nulls; this confirms feature engineering
    didn't accidentally introduce any (e.g. via a divide-by-zero)."""
    df = engineer_features(drop_duplicates(raw_df))
    assert df.isnull().sum().sum() == 0
