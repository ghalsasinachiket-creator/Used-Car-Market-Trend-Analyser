"""
data_processing.py
Cleaning + feature engineering for the CarDekho used-car dataset.

Run directly to regenerate data/processed/cleaned_data.csv from
data/raw/cardekho_raw.csv:

    python -m src.data_processing
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_PATH = "data/raw/cardekho_raw.csv"
PROCESSED_PATH = "data/processed/cleaned_data.csv"
CURRENT_YEAR = 2026


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    """Just reads the CSV. Kept as its own function (rather than inlined
    in build_pipeline) so tests can call it independently."""
    return pd.read_csv(path)


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Removes fully-identical rows. This dataset has 2 of them —
    duplicate listings would otherwise let the same car "vote twice"
    in any statistics or model we fit later."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    if removed:
        print(f"[data_processing] dropped {removed} exact duplicate row(s)")
    return df


def flag_outliers(df: pd.DataFrame, col: str = "Kms_Driven") -> pd.DataFrame:
    """IQR-based outlier flag. We FLAG rather than silently drop, so the
    decision is auditable and modeling code can choose to exclude flagged
    rows or down-weight them."""
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    df[f"{col}_outlier"] = ~df[col].between(lower, upper)
    n_flagged = df[f"{col}_outlier"].sum()
    print(f"[data_processing] flagged {n_flagged} outlier row(s) on {col} "
          f"(IQR bounds: {lower:,.0f} - {upper:,.0f})")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turns the 9 raw columns into features that are more directly
    useful to a model than the raw values were."""
    df = df.copy()
    df["Car_Age"] = CURRENT_YEAR - df["Year"]
    df["Price_Drop_Ratio"] = (
        (df["Present_Price"] - df["Selling_Price"]) / df["Present_Price"]
    ).clip(lower=0, upper=1)
    df["Kms_Per_Year"] = df["Kms_Driven"] / df["Car_Age"].replace(0, 1)
    df["Car_Name"] = df["Car_Name"].str.strip().str.lower()
    df["Is_First_Owner"] = (df["Owner"] == 0).astype(int)
    return df


def build_pipeline(raw_path: str = RAW_PATH,
                    processed_path: str = PROCESSED_PATH) -> pd.DataFrame:
    """Runs the full cleaning pipeline end-to-end and writes the result
    to disk. This is the one function everything else depends on."""
    df = load_raw(raw_path)
    df = drop_duplicates(df)
    df = flag_outliers(df)
    df = engineer_features(df)
    df.to_csv(processed_path, index=False)
    print(f"[data_processing] wrote {len(df)} rows -> {processed_path}")
    return df


if __name__ == "__main__":
    build_pipeline()
