"""
stats_tests.py
Hypothesis tests backing up the market-trend claims made in the
dashboard/README, instead of eyeballing a boxplot.

Run directly:
    python -m src.stats_tests
"""
from __future__ import annotations

import pandas as pd
from scipy import stats

from src.data_processing import PROCESSED_PATH


def anova_by_group(df: pd.DataFrame, group_col: str,
                    target_col: str = "Selling_Price") -> dict:
    """One-way ANOVA: does mean Selling_Price differ significantly across
    the categories of group_col? Falls back to Kruskal-Wallis since ANOVA
    assumptions are shaky on a 299-row dataset split into categories."""
    groups = [g[target_col].values for _, g in df.groupby(group_col)]
    f_stat, p_anova = stats.f_oneway(*groups)
    h_stat, p_kw = stats.kruskal(*groups)
    return {
        "group_col": group_col,
        "anova_F": round(f_stat, 3),
        "anova_p": p_anova,
        "kruskal_H": round(h_stat, 3),
        "kruskal_p": p_kw,
        "significant_at_0.05": bool(p_anova < 0.05 and p_kw < 0.05),
    }


def correlation_report(df: pd.DataFrame, target_col: str = "Selling_Price") -> pd.Series:
    """Correlation of every numeric column against the target, sorted by
    strength so the most informative features show up first."""
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr(numeric_only=True)[target_col].drop(target_col)
    return corr.sort_values(key=abs, ascending=False)


def run_all(processed_path: str = PROCESSED_PATH) -> None:
    df = pd.read_csv(processed_path)
    print("=== Correlation with Selling_Price ===")
    print(correlation_report(df).round(3).to_string())
    print("\n=== Group differences in Selling_Price ===")
    for col in ["Fuel_Type", "Seller_Type", "Transmission", "Owner"]:
        result = anova_by_group(df, col)
        sig = "SIGNIFICANT" if result["significant_at_0.05"] else "not significant"
        print(f"{col:14s} ANOVA p={result['anova_p']:.4g}  "
              f"Kruskal p={result['kruskal_p']:.4g}  -> {sig}")


if __name__ == "__main__":
    run_all()
