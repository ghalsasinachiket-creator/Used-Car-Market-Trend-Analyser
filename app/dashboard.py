"""
dashboard.py
Interactive Streamlit app: market-trend exploration + a price predictor
that explains each prediction with SHAP.

Run:
    streamlit run app/dashboard.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

DATA_PATH = "data/processed/cleaned_data.csv"
MODEL_PATH = "models/best_model.pkl"
META_PATH = "models/metadata.json"

st.set_page_config(page_title="CarDekho Market Trends", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    pipe = joblib.load(MODEL_PATH)
    meta = json.loads(Path(META_PATH).read_text())
    return pipe, meta


df = load_data()
pipe, meta = load_model()

st.title("Used-Car Market Trends & Price Prediction — CarDekho Dataset")
st.caption(
    "Data-Driven Market Trend Analysis and Resale Price Prediction for Used Cars. "
    f"{len(df)} listings, {df['Car_Name'].nunique()} models, years "
    f"{df['Year'].min()}–{df['Year'].max()}."
)

tab_trends, tab_predict = st.tabs(["📈 Market Trends", "🔮 Price Predictor"])

with tab_trends:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Price by registration year")
        fig = px.box(df, x="Year", y="Selling_Price", points="outliers")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Depreciation curve (price drop vs. age)")
        agg = df.groupby("Car_Age")["Price_Drop_Ratio"].mean().reset_index()
        fig = px.line(agg, x="Car_Age", y="Price_Drop_Ratio", markers=True)
        fig.update_yaxes(tickformat=".0%", title="Avg. value lost vs. new price")
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Selling price by fuel type")
        fig = px.violin(df, x="Fuel_Type", y="Selling_Price", box=True, color="Fuel_Type")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Fuel type differences are statistically significant "
                   "(ANOVA & Kruskal-Wallis p < 0.001 — see src/stats_tests.py).")
    with col4:
        st.subheader("Dealer vs. individual seller pricing")
        fig = px.box(df, x="Seller_Type", y="Selling_Price", color="Transmission")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature correlation with Selling Price")
    numeric_corr = df.select_dtypes(include="number").corr(numeric_only=True)["Selling_Price"] \
        .drop("Selling_Price").sort_values()
    fig = px.bar(numeric_corr, orientation="h",
                 labels={"value": "Correlation with Selling_Price", "index": "Feature"})
    st.plotly_chart(fig, use_container_width=True)

with tab_predict:
    st.subheader(f"Predict resale price ({meta['best_model']}, tuned, CV R² ≈ 0.92)")
    c1, c2, c3 = st.columns(3)
    with c1:
        present_price = st.number_input("Present (new) price, ₹ lakh", 0.3, 100.0, 8.0, 0.1)
        year = st.number_input("Registration year", 2003, 2026, 2018)
    with c2:
        kms_driven = st.number_input("Kms driven", 100, 500000, 30000, 1000)
        owner = st.selectbox("Owner count", [0, 1, 3])
    with c3:
        fuel_type = st.selectbox("Fuel type", sorted(df["Fuel_Type"].unique()))
        seller_type = st.selectbox("Seller type", sorted(df["Seller_Type"].unique()))
        transmission = st.selectbox("Transmission", sorted(df["Transmission"].unique()))

    car_age = 2026 - year
    kms_per_year = kms_driven / max(car_age, 1)
    is_first_owner = int(owner == 0)

    input_row = pd.DataFrame([{
        "Present_Price": present_price,
        "Kms_Driven": kms_driven,
        "Car_Age": car_age,
        "Kms_Per_Year": kms_per_year,
        "Is_First_Owner": is_first_owner,
        "Fuel_Type": fuel_type,
        "Seller_Type": seller_type,
        "Transmission": transmission,
    }])

    if st.button("Predict price", type="primary"):
        pred = pipe.predict(input_row)[0]
        st.metric("Predicted selling price", f"₹ {pred:.2f} lakh")

        model = pipe.named_steps["model"]
        X_t = pipe.named_steps["prep"].transform(input_row)
        feature_names = pipe.named_steps["prep"].get_feature_names_out()

        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.LinearExplainer(model, X_t)
        sv = explainer.shap_values(X_t)[0]
        base = explainer.expected_value

        contrib = pd.Series(sv, index=feature_names).sort_values()
        fig = px.bar(contrib, orientation="h",
                     title="Why this prediction: SHAP contribution per feature (₹ lakh)",
                     labels={"value": "Impact on predicted price", "index": "Feature"})
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Base value (avg. prediction): ₹{base:.2f} lakh. "
                   "Bars show how each input pushed the prediction up or down from there.")

st.divider()
st.caption("Data-Driven Market Trend Analysis and Resale Price Prediction for Used Cars — "
           "CarDekho dataset · XGBoost + SHAP · 5-fold cross-validated")
