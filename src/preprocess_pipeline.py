import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REDUNDANT_COLUMNS = ["TotalTransactions", "DaysSinceFirstPurchase"]
ID_COLUMN = "CustomerID"
TARGET_COLUMN = "FutureRevenue"
CATEGORICAL_COLUMNS = ["Country"]
MIN_COUNTRY_FREQUENCY = 5


def collapse_rare_countries(df, min_freq=MIN_COUNTRY_FREQUENCY):
    df = df.copy()
    counts = df["Country"].value_counts()
    rare = counts[counts < min_freq].index
    df["Country"] = df["Country"].where(~df["Country"].isin(rare), "Other")
    return df


def get_feature_columns(df):
    exclude = [ID_COLUMN, TARGET_COLUMN] + REDUNDANT_COLUMNS
    return [c for c in df.columns if c not in exclude]


def build_pipeline(numeric_cols, categorical_cols):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_transformer, numeric_cols),
        ("categorical", categorical_transformer, categorical_cols),
    ])
    return Pipeline(steps=[("preprocessor", preprocessor)])


def fit_and_transform(train_df):
    train_df = collapse_rare_countries(train_df)
    feature_cols = get_feature_columns(train_df)
    numeric_cols = [c for c in feature_cols if c not in CATEGORICAL_COLUMNS]
    pipeline = build_pipeline(numeric_cols, CATEGORICAL_COLUMNS)
    X_train = pipeline.fit_transform(train_df[feature_cols])
    feature_names = (
        numeric_cols
        + list(pipeline.named_steps["preprocessor"].named_transformers_["categorical"]
               .named_steps["onehot"].get_feature_names_out(CATEGORICAL_COLUMNS))
    )
    return X_train, pipeline, feature_names, feature_cols


def transform(test_df, pipeline, feature_cols):
    test_df = collapse_rare_countries(test_df)
    return pipeline.transform(test_df[feature_cols])


if __name__ == "__main__":
    train_df = pd.read_csv("data/processed/train_table.csv")
    test_df = pd.read_csv("data/processed/test_table.csv")
    X_train, pipeline, feature_names, feature_cols = fit_and_transform(train_df)
    X_test = transform(test_df, pipeline, feature_cols)
    y_train = train_df[TARGET_COLUMN].values
    y_test = test_df[TARGET_COLUMN].values
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    joblib.dump(pipeline, "models/preprocessing_pipeline.joblib")
    joblib.dump(feature_names, "models/feature_names.joblib")
    joblib.dump(feature_cols, "models/raw_feature_columns.joblib")
    np.save("data/processed/X_train.npy", X_train)
    np.save("data/processed/X_test.npy", X_test)
    np.save("data/processed/y_train.npy", y_train)
    np.save("data/processed/y_test.npy", y_test)
    print("Saved pipeline and arrays.")
