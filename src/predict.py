"""
predict.py

Production inference script: takes RAW transaction data for a set of
customers and returns predicted CLV + segment, using ONLY the saved
artifacts from training (never re-fits anything).

Usage:
    python src/predict.py --input data/raw/new_transactions.csv
"""

import argparse
import numpy as np
import pandas as pd
import joblib

from preprocessing import clean_pipeline
from features import build_feature_table
from preprocess_pipeline import collapse_rare_countries, transform
from segment import assign_segments

MODELS_DIR = "models"


def load_artifacts():
    return {
        "model": joblib.load(f"{MODELS_DIR}/final_model.joblib"),
        "preprocessing_pipeline": joblib.load(f"{MODELS_DIR}/preprocessing_pipeline.joblib"),
        "feature_names": joblib.load(f"{MODELS_DIR}/feature_names.joblib"),
        "raw_feature_columns": joblib.load(f"{MODELS_DIR}/raw_feature_columns.joblib"),
    }


def score_new_customers(raw_filepath: str, snapshot_date: pd.Timestamp = None) -> pd.DataFrame:
    artifacts = load_artifacts()
    clean_df = clean_pipeline(raw_filepath, min_transactions=1)
    if snapshot_date is None:
        snapshot_date = clean_df["InvoiceDate"].max() + pd.Timedelta(days=1)

    feature_table = build_feature_table(clean_df, snapshot_date)
    feature_table = collapse_rare_countries(feature_table)

    X = transform(feature_table, artifacts["preprocessing_pipeline"], artifacts["raw_feature_columns"])
    predicted_clv = np.clip(np.expm1(artifacts["model"].predict(X)), 0, None)

    result = pd.DataFrame({
        "CustomerID": feature_table["CustomerID"],
        "PredictedCLV": predicted_clv,
    })
    result["Segment"] = assign_segments(result["PredictedCLV"])
    return result.sort_values("PredictedCLV", ascending=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score new customers with the trained CLV model")
    parser.add_argument("--input", default="data/raw/online_retail_II.csv")
    parser.add_argument("--output", default="outputs/reports/new_predictions.csv")
    args = parser.parse_args()

    predictions = score_new_customers(args.input)
    predictions.to_csv(args.output, index=False)
    print(f"Scored {len(predictions):,} customers -> {args.output}")
    print(predictions.head(10).to_string(index=False))
