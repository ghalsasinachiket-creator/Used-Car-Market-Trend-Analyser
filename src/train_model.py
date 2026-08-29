"""
train_model.py
Trains and compares multiple regressors on the cleaned CarDekho data
using k-fold cross-validation, tunes the best-performing model family,
and saves it + a SHAP explainer.

Run directly:
    python -m src.train_model
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.data_processing import PROCESSED_PATH

warnings.filterwarnings("ignore", category=UserWarning)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "Selling_Price"
NUMERIC_FEATURES = [
    "Present_Price", "Kms_Driven", "Car_Age",
    "Kms_Per_Year", "Is_First_Owner",
]
CATEGORICAL_FEATURES = ["Fuel_Type", "Seller_Type", "Transmission"]


def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def get_candidate_models() -> dict:
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=42),
        "XGBoost": XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
        ),
    }


def cross_validate_models(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    scoring = {
        "rmse": make_scorer(_rmse, greater_is_better=False),
        "mae": make_scorer(mean_absolute_error, greater_is_better=False),
        "r2": make_scorer(r2_score),
    }
    rows = []
    for name, model in get_candidate_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        scores = cross_validate(pipe, X, y, cv=kf, scoring=scoring)
        rows.append({
            "model": name,
            "RMSE_mean": -scores["test_rmse"].mean(),
            "RMSE_std": scores["test_rmse"].std(),
            "MAE_mean": -scores["test_mae"].mean(),
            "R2_mean": scores["test_r2"].mean(),
            "R2_std": scores["test_r2"].std(),
        })
    return pd.DataFrame(rows).sort_values("RMSE_mean").reset_index(drop=True)


def tune_best_model(df: pd.DataFrame, best_model_name: str, k: int = 5):
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    param_grids = {
        "RandomForest": (RandomForestRegressor(random_state=42),
            {"model__n_estimators": [200, 400], "model__max_depth": [None, 6, 10],
             "model__min_samples_leaf": [1, 2, 4]}),
        "XGBoost": (XGBRegressor(random_state=42),
            {"model__n_estimators": [200, 400], "model__max_depth": [3, 4, 6],
             "model__learning_rate": [0.03, 0.05, 0.1]}),
        "Ridge": (Ridge(), {"model__alpha": [0.1, 1.0, 5.0, 10.0]}),
        "Lasso": (Lasso(), {"model__alpha": [0.01, 0.05, 0.1, 0.5]}),
        "LinearRegression": (LinearRegression(), {}),
    }
    model, grid = param_grids[best_model_name]
    pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
    if not grid:
        pipe.fit(X, y)
        return pipe, {}
    search = GridSearchCV(pipe, grid, cv=kf,
                           scoring=make_scorer(_rmse, greater_is_better=False), n_jobs=-1)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def compute_shap(pipe: Pipeline, df: pd.DataFrame, sample_size: int = 100):
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].sample(min(sample_size, len(df)), random_state=42)
    X_transformed = pipe.named_steps["prep"].transform(X)
    feature_names = pipe.named_steps["prep"].get_feature_names_out()
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_transformed)
    shap_values = explainer.shap_values(X_transformed)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.Series(mean_abs_shap, index=feature_names).sort_values(ascending=False)
    return importance


def main():
    df = pd.read_csv(PROCESSED_PATH)
    print("=== 5-fold CV comparison (baseline hyperparameters) ===")
    cv_results = cross_validate_models(df)
    print(cv_results.to_string(index=False))
    cv_results.to_csv(MODEL_DIR / "cv_results.csv", index=False)

    best_name = cv_results.iloc[0]["model"]
    print(f"\nBest baseline model: {best_name}")
    print(f"\n=== Tuning {best_name} ===")
    best_pipe, best_params = tune_best_model(df, best_name)
    print(f"Best params: {best_params}")

    joblib.dump(best_pipe, MODEL_DIR / "best_model.pkl")
    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump({"best_model": best_name, "best_params": best_params,
                    "numeric_features": NUMERIC_FEATURES,
                    "categorical_features": CATEGORICAL_FEATURES}, f, indent=2)
    print(f"Saved model -> {MODEL_DIR / 'best_model.pkl'}")

    print("\n=== SHAP feature importance (mean |SHAP value|) ===")
    try:
        importance = compute_shap(best_pipe, df)
        print(importance.round(3).to_string())
        importance.to_csv(MODEL_DIR / "shap_importance.csv")
    except Exception as e:
        print(f"SHAP skipped ({e}) — model type may not support the chosen explainer.")


if __name__ == "__main__":
    main()
