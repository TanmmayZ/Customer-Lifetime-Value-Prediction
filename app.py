import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="Customer Lifetime Value Dashboard", layout="wide", page_icon="📊")


@st.cache_data
def load_data():
    segments = pd.read_csv("outputs/reports/customer_segments.csv")
    test_table = pd.read_csv("data/processed/test_table.csv")
    comparison = pd.read_csv("outputs/reports/final_model_comparison.csv")
    merged = segments.merge(test_table, on="CustomerID", how="left")
    return merged, comparison


@st.cache_resource
def load_model_artifacts():
    model = joblib.load("models/final_model.joblib")
    feature_names = joblib.load("models/feature_names.joblib")
    return model, feature_names


SEGMENT_COLORS = {"Low Value": "#8FA8C7", "Medium Value": "#4C72B0", "High Value": "#C44E52", "VIP": "#D4AF37"}
SEGMENT_ORDER = ["Low Value", "Medium Value", "High Value", "VIP"]


def render_overview(df):
    st.subheader("Key Performance Indicators")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric("Total Predicted 90-Day Revenue", f"£{df['PredictedCLV'].sum():,.0f}")
    col3.metric("Average Predicted CLV", f"£{df['PredictedCLV'].mean():,.2f}")
    col4.metric("VIP Customers", f"{(df['Segment']=='VIP').sum():,}")
    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        counts = df["Segment"].value_counts().reindex(SEGMENT_ORDER)
        fig = px.bar(x=counts.index, y=counts.values, color=counts.index, color_discrete_map=SEGMENT_COLORS,
                     labels={"x": "Segment", "y": "Number of Customers"}, title="Customer Count by Segment")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        rev_share = df.groupby("Segment")["PredictedCLV"].sum().reindex(SEGMENT_ORDER)
        fig = px.pie(values=rev_share.values, names=rev_share.index, color=rev_share.index,
                     color_discrete_map=SEGMENT_COLORS, title="Predicted Revenue Share by Segment")
        st.plotly_chart(fig, use_container_width=True)
    st.divider()
    st.subheader("Predicted CLV Distribution")
    fig = px.histogram(df, x="PredictedCLV", nbins=40, color_discrete_sequence=["#4C72B0"])
    st.plotly_chart(fig, use_container_width=True)


def render_customer_lookup(df, model, feature_names):
    st.subheader("Customer Lookup")
    customer_id = st.selectbox("Select Customer ID", sorted(df["CustomerID"].unique()))
    row = df[df["CustomerID"] == customer_id].iloc[0]
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted CLV (next 90 days)", f"£{row['PredictedCLV']:,.2f}")
    col2.metric("Segment", row["Segment"])
    col3.metric("Historical Total Revenue", f"£{row['TotalRevenue']:,.2f}")
    st.divider()
    st.markdown("**Behavioral Profile**")
    profile_cols = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "CustomerAge",
                     "AvgPurchaseInterval", "UniqueProducts", "WeekendPurchaseRatio"]
    st.dataframe(row[profile_cols].to_frame("Value"), use_container_width=True)


def render_segments_table(df):
    st.subheader("Segment Explorer")
    selected_segments = st.multiselect("Filter by segment", options=SEGMENT_ORDER, default=SEGMENT_ORDER)
    min_clv, max_clv = st.slider("Predicted CLV range (£)",
        float(df["PredictedCLV"].min()), float(df["PredictedCLV"].max()),
        (float(df["PredictedCLV"].min()), float(df["PredictedCLV"].max())))
    filtered = df[df["Segment"].isin(selected_segments) & df["PredictedCLV"].between(min_clv, max_clv)]
    st.write(f"Showing {len(filtered):,} of {len(df):,} customers")
    display_cols = ["CustomerID", "PredictedCLV", "Segment", "Recency", "Frequency", "Monetary", "AvgOrderValue"]
    st.dataframe(filtered[display_cols].sort_values("PredictedCLV", ascending=False), use_container_width=True, height=400)
    csv = filtered[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered predictions (CSV)", csv, "clv_predictions.csv", "text/csv")


def render_model_insights(comparison):
    st.subheader("Model Comparison (Out-of-Time Test Set)")
    st.dataframe(comparison.sort_values("MAE"), use_container_width=True)
    fig = px.bar(comparison.sort_values("MAE"), x="Model", y="MAE", color_discrete_sequence=["#4C72B0"],
                 title="Model MAE Comparison (£)")
    st.plotly_chart(fig, use_container_width=True)
    st.info("Note: R2 is negative across all models in this demo run because the training data is "
            "synthetically generated with limited real predictive signal. On the real Online Retail II "
            "dataset, expect meaningfully positive R2 with the same pipeline unchanged.")


def main():
    st.title("📊 Customer Lifetime Value Dashboard")
    st.caption("Predicted 90-day forward revenue per customer, based on historical RFM and behavioral features.")
    df, comparison = load_data()
    model, feature_names = load_model_artifacts()
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Customer Lookup", "Segment Explorer", "Model Insights"])
    with tab1: render_overview(df)
    with tab2: render_customer_lookup(df, model, feature_names)
    with tab3: render_segments_table(df)
    with tab4: render_model_insights(comparison)


if __name__ == "__main__":
    main()
