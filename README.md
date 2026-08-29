#  Used-Car Market Trend Analyser

**Data-driven market trend analysis and resale price prediction for used cars.** An end-to-end pipeline that cleans the CarDekho used-car dataset, statistically tests what actually drives resale price, trains and tunes an ensemble model to predict it, and explains every prediction with SHAP — wrapped in an interactive Streamlit dashboard.

** Live demo:** [used-car-market-trend-analyser](https://used-car-market-trend-analysergit-jdd7bnnmmvr9nrjstbpkel.streamlit.app/)

---

## What it does

| Stage | What happens |
|---|---|
| **Clean** | Drop exact duplicates, flag `Kms_Driven` outliers (IQR method), engineer 4 new features |
| **Test** | ANOVA + Kruskal-Wallis to confirm which categorical factors *actually* move price, not just eyeball a boxplot |
| **Model** | 5-fold CV across 5 regressors (Linear, Ridge, Lasso, Random Forest, XGBoost), then `GridSearchCV`-tune the winner |
| **Explain** | SHAP values for global feature importance and per-prediction breakdowns |
| **Serve** | A two-tab Streamlit dashboard — market trends explorer + live price predictor |

## Key findings

Run on the cleaned dataset (299 listings, after removing 2 exact duplicates):

- **`Present_Price` (original showroom price) is by far the strongest predictor** of resale value — correlation of **0.876** with `Selling_Price`, and the single largest SHAP contributor by a wide margin.
- **Car age matters, but mileage barely does on its own.** `Car_Age` correlates at **-0.234**, while raw `Kms_Driven` correlates at just **0.029** — once you already know a car's age and original price, how many kilometres it's driven adds surprisingly little extra signal.
- **Fuel type, seller type, and transmission all significantly affect price** (ANOVA & Kruskal-Wallis, all p < 0.01) — e.g. diesel and automatic cars command a premium over petrol/manual. Owner count (0/1/3 previous owners) does **not** show a statistically significant effect (ANOVA p = 0.22).
- **The tuned XGBoost model explains ~92% of price variance** (5-fold CV R² = 0.921) with a mean absolute error of ~₹0.65 lakh — comfortably beating linear baselines (R² ≈ 0.85).

## Model performance (5-fold cross-validation)

| Model | RMSE (₹ lakh) | MAE (₹ lakh) | R² |
|---|---|---|---|
| **XGBoost (tuned)** | **1.30** | **0.65** | **0.921** |
| Random Forest | 1.69 | 0.80 | 0.848 |
| Ridge | 1.85 | 1.23 | 0.855 |
| Linear Regression | 1.86 | 1.23 | 0.853 |
| Lasso | 1.88 | 1.20 | 0.850 |

Best hyperparameters found via grid search: `n_estimators=200`, `max_depth=6`, `learning_rate=0.1`.

**Top SHAP feature contributions** (mean absolute impact on predicted price): `Present_Price` ≫ `Car_Age` > `Kms_Driven` > `Fuel_Type (Diesel)` > `Kms_Per_Year` > `Transmission (Automatic)`.

## Dashboard

The Streamlit app has two tabs:

- ** Market Trends** — price by registration year, depreciation curve (value lost vs. age), price by fuel type, dealer vs. individual pricing, and a full feature-correlation chart.
- ** Price Predictor** — enter a car's specs (present price, year, kms driven, owner count, fuel/seller/transmission type) and get a predicted resale price plus a SHAP waterfall showing exactly why the model landed on that number.

## Dataset

[CarDekho used-car dataset](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) — 301 listings, 9 raw columns, 98 unique car models, registration years 2003–2018, selling prices ranging ₹0.1–35 lakh.

| Column | Description |
|---|---|
| `Car_Name`, `Year` | Model name, registration year |
| `Selling_Price`, `Present_Price` | Resale price and original showroom price (₹ lakh) |
| `Kms_Driven`, `Owner` | Odometer reading, number of previous owners |
| `Fuel_Type`, `Seller_Type`, `Transmission` | Petrol/Diesel/CNG, Dealer/Individual, Manual/Automatic |

**Engineered features:** `Car_Age`, `Price_Drop_Ratio` (depreciation as a fraction of original price, clipped to 0–1), `Kms_Per_Year`, `Is_First_Owner`, and an IQR-based `Kms_Driven_outlier` flag.

## Project structure

```
Used-Car-Market-Trend-Analyser/
├── app/
│   └── dashboard.py            # Streamlit app — trends + price predictor
├── data/
│   ├── raw/cardekho_raw.csv        # Original dataset (301 listings)
│   └── processed/cleaned_data.csv  # Cleaned + feature-engineered (299 listings)
├── models/
│   ├── best_model.pkl           # Serialized, tuned XGBoost pipeline
│   ├── cv_results.csv           # 5-fold CV comparison across model families
│   ├── metadata.json            # Best model name, params, feature lists
│   └── shap_importance.csv      # Mean |SHAP value| per feature
├── src/
│   ├── data_processing.py       # Cleaning + feature engineering
│   ├── stats_tests.py           # ANOVA / Kruskal-Wallis + correlation
│   └── train_model.py           # CV comparison, tuning, SHAP
├── tests/
│   └── test_data_processing.py  # Unit tests for the cleaning pipeline
├── requirements.txt
└── conftest.py
```

## Getting started

```bash
# 1. Clone and install
git clone https://github.com/ghalsasinachiket-creator/Used-Car-Market-Trend-Analyser.git
cd Used-Car-Market-Trend-Analyser
pip install -r requirements.txt

# 2. Rebuild the pipeline from raw data (optional — processed data & model are already committed)
python -m src.data_processing   # raw -> data/processed/cleaned_data.csv
python -m src.stats_tests       # prints correlation + ANOVA/Kruskal-Wallis results
python -m src.train_model       # CV comparison, tuning, saves model + SHAP importance

# 3. Launch the dashboard
streamlit run app/dashboard.py
```

Run the test suite with:

```bash
pytest tests/ -v
```

## Tech stack

**Data & stats:** pandas, NumPy, SciPy · **Modeling:** scikit-learn, XGBoost · **Explainability:** SHAP · **Dashboard:** Streamlit, Plotly · **Testing:** pytest

## Possible next steps

- Expand beyond the 299-row CarDekho sample with a larger, more recent used-car dataset
- Add confidence intervals around each price prediction, not just a point estimate
- Track model drift if the dashboard is fed live listings over time
