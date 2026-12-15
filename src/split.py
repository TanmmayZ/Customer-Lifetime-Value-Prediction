import pandas as pd
import sys
sys.path.insert(0, "src")
from target import build_modeling_table


def time_based_split(df):
    historical_start = df["InvoiceDate"].min()
    print("Building TRAIN modeling table")
    train_table = build_modeling_table(
        df, historical_start=historical_start,
        cutoff_date=pd.Timestamp("2010-10-01"), target_end=pd.Timestamp("2011-01-01"),
    )
    print("\nBuilding TEST modeling table")
    test_table = build_modeling_table(
        df, historical_start=historical_start,
        cutoff_date=pd.Timestamp("2011-01-01"), target_end=pd.Timestamp("2011-04-01"),
    )
    return train_table, test_table


if __name__ == "__main__":
    clean = pd.read_csv("data/processed/cleaned_transactions.csv", parse_dates=["InvoiceDate"])
    train_table, test_table = time_based_split(clean)
    train_table.to_csv("data/processed/train_table.csv", index=False)
    test_table.to_csv("data/processed/test_table.csv", index=False)
    print(f"\nTrain shape: {train_table.shape}")
    print(f"Test shape:  {test_table.shape}")
