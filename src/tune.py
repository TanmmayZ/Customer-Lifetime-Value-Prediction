import numpy as np
import joblib
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

RANDOM_STATE = 42


def tune_xgboost(X_train, y_train_log):
    param_dist = {
        "n_estimators": randint(100, 500), "max_depth": randint(2, 7),
        "learning_rate": uniform(0.01, 0.19), "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.6, 0.4), "min_child_weight": randint(1, 10),
    }
    base_model = xgb.XGBRegressor(random_state=RANDOM_STATE, verbosity=0)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    random_search = RandomizedSearchCV(base_model, param_distributions=param_dist, n_iter=40,
        scoring="neg_mean_absolute_error", cv=kf, random_state=RANDOM_STATE, n_jobs=-1)
    random_search.fit(X_train, y_train_log)
    print("Stage 1 best params:", random_search.best_params_)
    print(f"Stage 1 best CV MAE: {-random_search.best_score_:.4f}")
    best = random_search.best_params_
    param_grid = {
        "n_estimators": sorted({max(50, best["n_estimators"] - 50), best["n_estimators"], best["n_estimators"] + 50}),
        "max_depth": sorted({max(2, best["max_depth"] - 1), best["max_depth"], best["max_depth"] + 1}),
        "learning_rate": sorted({round(max(0.01, best["learning_rate"] - 0.02), 3), round(best["learning_rate"], 3)}),
    }
    grid_search = GridSearchCV(
        xgb.XGBRegressor(random_state=RANDOM_STATE, verbosity=0, subsample=best["subsample"],
                          colsample_bytree=best["colsample_bytree"], min_child_weight=best["min_child_weight"]),
        param_grid=param_grid, scoring="neg_mean_absolute_error", cv=kf, n_jobs=-1)
    grid_search.fit(X_train, y_train_log)
    print("Stage 2 best params:", grid_search.best_params_)
    print(f"Stage 2 best CV MAE: {-grid_search.best_score_:.4f}")
    return grid_search.best_estimator_


def tune_random_forest(X_train, y_train_log):
    param_dist = {
        "n_estimators": randint(100, 500), "max_depth": randint(3, 12),
        "min_samples_split": randint(2, 15), "min_samples_leaf": randint(1, 8),
        "max_features": uniform(0.4, 0.6),
    }
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    random_search = RandomizedSearchCV(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=param_dist, n_iter=30, scoring="neg_mean_absolute_error", cv=kf,
        random_state=RANDOM_STATE, n_jobs=-1)
    random_search.fit(X_train, y_train_log)
    print("RandomForest best params:", random_search.best_params_)
    print(f"RandomForest best CV MAE: {-random_search.best_score_:.4f}")
    return random_search.best_estimator_


if __name__ == "__main__":
    X_train = np.load("data/processed/X_train.npy")
    y_train = np.load("data/processed/y_train.npy")
    y_train_log = np.log1p(y_train)
    best_xgb = tune_xgboost(X_train, y_train_log)
    best_rf = tune_random_forest(X_train, y_train_log)
    joblib.dump(best_xgb, "models/best_xgboost.joblib")
    joblib.dump(best_rf, "models/best_random_forest.joblib")
    print("Saved tuned models.")
