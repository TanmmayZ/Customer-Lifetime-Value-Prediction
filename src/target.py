import pandas as pd
from features import build_feature_table


def build_modeling_table(df, historical_start, cutoff_date, target_end):
    historical = df[(df["InvoiceDate"] >= historical_start) & (df["InvoiceDate"] < cutoff_date)]
    future = df[(df["InvoiceDate"] >= cutoff_date) & (df["InvoiceDate"] < target_end)]
    print(f"Historical window: {historical_start.date()} -> {cutoff_date.date()} "
          f"({len(historical):,} transactions, {historical['CustomerID'].nunique():,} customers)")
    print(f"Target window:     {cutoff_date.date()} -> {target_end.date()} "
          f"({len(future):,} transactions, {future['CustomerID'].nunique():,} customers)")
    features = build_feature_table(historical, snapshot_date=cutoff_date)
    target = future.groupby("CustomerID")["Revenue"].sum().rename("FutureRevenue")
    modeling_table = features.merge(target, on="CustomerID", how="left")
    modeling_table["FutureRevenue"] = modeling_table["FutureRevenue"].fillna(0.0)
    return modeling_table


if __name__ == "__main__":
    clean = pd.read_csv("data/processed/cleaned_transactions.csv", parse_dates=["InvoiceDate"])
    historical_start = clean["InvoiceDate"].min()
    cutoff_date = pd.Timestamp("2010-10-01")
    target_end = pd.Timestamp("2011-01-01")
    modeling_table = build_modeling_table(clean, historical_start, cutoff_date, target_end)
    modeling_table.to_csv("data/processed/modeling_table.csv", index=False)
    print(f"\nModeling table shape: {modeling_table.shape}")
