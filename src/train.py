import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_score
import xgboost as xgb
import lightgbm as lgb
import joblib

RANDOM_STATE = 42


def get_model_zoo():
    return {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE),
        "XGBoost": xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, verbosity=0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1),
    }


def cross_validate_models(X_train, y_train_log):
    models = get_model_zoo()
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train_log, cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1)
        mae_scores = -scores
        results.append({"Model": name, "CV_MAE_mean(log)": mae_scores.mean(), "CV_MAE_std(log)": mae_scores.std()})
        print(f"{name:<20} CV MAE (log-space): {mae_scores.mean():.4f} +/- {mae_scores.std():.4f}")
    return pd.DataFrame(results).sort_values("CV_MAE_mean(log)")


def train_final_models(X_train, y_train_log):
    models = get_model_zoo()
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train_log)
        fitted[name] = model
    return fitted


if __name__ == "__main__":
    X_train = np.load("data/processed/X_train.npy")
    y_train = np.load("data/processed/y_train.npy")
    y_train_log = np.log1p(y_train)
    cv_results = cross_validate_models(X_train, y_train_log)
    print(cv_results.to_string(index=False))
    fitted_models = train_final_models(X_train, y_train_log)
    joblib.dump(fitted_models, "models/all_fitted_models.joblib")
    cv_results.to_csv("outputs/reports/cv_comparison.csv", index=False)
    print("Saved models and CV comparison.")
