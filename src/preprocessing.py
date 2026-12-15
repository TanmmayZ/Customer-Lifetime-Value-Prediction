import numpy as np
import pandas as pd


def load_raw_data(filepath: str) -> pd.DataFrame:
    if filepath.endswith(".csv"):
        df = pd.read_csv(filepath, parse_dates=["InvoiceDate"])
    else:
        df = pd.read_excel(filepath)
    return df


def _log_step(df_before, df_after, step_name):
    removed = len(df_before) - len(df_after)
    pct = removed / len(df_before) * 100 if len(df_before) else 0
    print(f"[{step_name}] removed {removed:,} rows ({pct:.2f}%) -> {len(df_after):,} rows remain")


def standardize_dtypes(df):
    df = df.copy()
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def remove_missing_customer_ids(df):
    before = df
    after = df.dropna(subset=["CustomerID"]).copy()
    after["CustomerID"] = after["CustomerID"].astype(int).astype(str)
    _log_step(before, after, "remove_missing_customer_ids")
    return after


def remove_missing_descriptions(df):
    before = df
    after = df.dropna(subset=["Description"]).copy()
    _log_step(before, after, "remove_missing_descriptions")
    return after


def remove_duplicates(df):
    before = df
    after = df.drop_duplicates().copy()
    _log_step(before, after, "remove_duplicates")
    return after


def remove_cancelled_invoices(df):
    before = df
    after = df[~df["Invoice"].str.startswith("C")].copy()
    _log_step(before, after, "remove_cancelled_invoices")
    return after


def remove_invalid_quantities_and_prices(df):
    before = df
    after = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    _log_step(before, after, "remove_invalid_quantities_and_prices")
    return after


def add_revenue_column(df):
    df = df.copy()
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


def remove_outliers_iqr(df, column="Revenue", k=3.0):
    before = df
    q1, q3 = df[column].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    after = df[(df[column] >= lower) & (df[column] <= upper)].copy()
    _log_step(before, after, f"remove_outliers_iqr({column}, k={k})")
    return after


def filter_active_customers(df, min_transactions=2):
    before = df
    invoice_counts = df.groupby("CustomerID")["Invoice"].nunique()
    valid_customers = invoice_counts[invoice_counts >= min_transactions].index
    after = df[df["CustomerID"].isin(valid_customers)].copy()
    _log_step(before, after, f"filter_active_customers(min={min_transactions})")
    return after


def clean_pipeline(filepath: str, min_transactions: int = 2) -> pd.DataFrame:
    print(f"Loading raw data from {filepath} ...")
    df = load_raw_data(filepath)
    print(f"Raw rows: {len(df):,}\n")
    df = standardize_dtypes(df)
    df = remove_missing_customer_ids(df)
    df = remove_missing_descriptions(df)
    df = remove_duplicates(df)
    df = remove_cancelled_invoices(df)
    df = remove_invalid_quantities_and_prices(df)
    df = add_revenue_column(df)
    df = remove_outliers_iqr(df, column="Revenue", k=3.0)
    df = filter_active_customers(df, min_transactions=min_transactions)
    print(f"\nFinal clean rows: {len(df):,}")
    print(f"Unique customers: {df['CustomerID'].nunique():,}")
    return df


if __name__ == "__main__":
    cleaned = clean_pipeline("data/raw/online_retail_II.csv", min_transactions=2)
    cleaned.to_csv("data/processed/cleaned_transactions.csv", index=False)
    print("\nSaved -> data/processed/cleaned_transactions.csv")
