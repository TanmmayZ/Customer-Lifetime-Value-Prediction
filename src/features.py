import numpy as np
import pandas as pd


def _order_level(df):
    return df.groupby(["CustomerID", "Invoice"]).agg(
        OrderRevenue=("Revenue", "sum"),
        OrderQuantity=("Quantity", "sum"),
        OrderDate=("InvoiceDate", "min"),
        LineItems=("StockCode", "count"),
    ).reset_index()


def rfm_features(df, snapshot_date):
    return df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
    )


def order_value_features(order_df):
    return order_df.groupby("CustomerID").agg(
        AvgOrderValue=("OrderRevenue", "mean"),
        MaxOrderValue=("OrderRevenue", "max"),
        MinOrderValue=("OrderRevenue", "min"),
        StdSpending=("OrderRevenue", "std"),
    ).fillna({"StdSpending": 0})


def tenure_and_timing_features(df, order_df, snapshot_date):
    first_purchase = df.groupby("CustomerID")["InvoiceDate"].min()
    last_purchase = df.groupby("CustomerID")["InvoiceDate"].max()
    days_since_first = (snapshot_date - first_purchase).dt.days
    days_since_last = (snapshot_date - last_purchase).dt.days
    customer_lifetime = (last_purchase - first_purchase).dt.days

    def _avg_interval(group):
        dates = group.sort_values().unique()
        if len(dates) < 2:
            return np.nan
        diffs = np.diff(dates).astype("timedelta64[D]").astype(int)
        return diffs.mean()

    avg_interval = order_df.groupby("CustomerID")["OrderDate"].apply(_avg_interval)
    result = pd.DataFrame({
        "CustomerAge": days_since_first,
        "DaysSinceFirstPurchase": days_since_first,
        "DaysSinceLastPurchase": days_since_last,
        "CustomerLifetime": customer_lifetime,
        "AvgPurchaseInterval": avg_interval,
    })
    result["AvgPurchaseInterval"] = result["AvgPurchaseInterval"].fillna(result["AvgPurchaseInterval"].median())
    return result


def product_diversity_features(df):
    grouped = df.groupby("CustomerID").agg(
        UniqueProducts=("StockCode", "nunique"),
        TotalQuantity=("Quantity", "sum"),
        TotalLines=("StockCode", "count"),
    )
    orders_per_customer = df.groupby("CustomerID")["Invoice"].nunique()
    grouped["ProductDiversity"] = grouped["UniqueProducts"] / orders_per_customer
    grouped["AvgBasketSize"] = grouped["TotalLines"] / orders_per_customer
    grouped["AvgQuantity"] = grouped["TotalQuantity"] / orders_per_customer
    return grouped[["UniqueProducts", "ProductDiversity", "AvgBasketSize", "AvgQuantity"]]


def temporal_pattern_features(df):
    df = df.copy()
    df["IsWeekend"] = df["InvoiceDate"].dt.dayofweek >= 5
    tenure_months = df.groupby("CustomerID")["InvoiceDate"].agg(lambda x: max((x.max() - x.min()).days / 30.44, 1))
    orders_per_customer = df.groupby("CustomerID")["Invoice"].nunique()
    monthly_purchases = orders_per_customer / tenure_months
    weekend_orders = df[df["IsWeekend"]].groupby("CustomerID")["Invoice"].nunique()
    weekend_ratio = (weekend_orders / orders_per_customer).fillna(0)
    return pd.DataFrame({"MonthlyPurchases": monthly_purchases, "WeekendPurchaseRatio": weekend_ratio})


def country_feature(df):
    mode_country = df.groupby("CustomerID")["Country"].agg(lambda x: x.mode().iloc[0])
    return mode_country.to_frame("Country")


def totals_features(df):
    return df.groupby("CustomerID").agg(
        TotalTransactions=("Invoice", "nunique"),
        TotalRevenue=("Revenue", "sum"),
    )


def build_feature_table(df, snapshot_date):
    order_df = _order_level(df)
    tables = [
        rfm_features(df, snapshot_date),
        order_value_features(order_df),
        tenure_and_timing_features(df, order_df, snapshot_date),
        product_diversity_features(df),
        temporal_pattern_features(df),
        country_feature(df),
        totals_features(df),
    ]
    feature_table = tables[0]
    for t in tables[1:]:
        feature_table = feature_table.join(t, how="left")
    return feature_table.reset_index()


if __name__ == "__main__":
    clean = pd.read_csv("data/processed/cleaned_transactions.csv", parse_dates=["InvoiceDate"])
    snapshot = clean["InvoiceDate"].max() + pd.Timedelta(days=1)
    features = build_feature_table(clean, snapshot)
    features.to_csv("data/processed/customer_features_full_history.csv", index=False)
    print(f"Feature table shape: {features.shape}")
