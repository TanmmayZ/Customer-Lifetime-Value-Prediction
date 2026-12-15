import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve, KFold

PLOT_DIR = "outputs/plots"


def mape(y_true, y_pred, epsilon=1.0):
    return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100


def evaluate_model(model, X_test, y_test_actual, name):
    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_pred = np.clip(y_pred, 0, None)
    return {
        "Model": name, "MAE": mean_absolute_error(y_test_actual, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test_actual, y_pred)),
        "R2": r2_score(y_test_actual, y_pred), "MAPE": mape(y_test_actual, y_pred),
        "y_pred": y_pred,
    }


def plot_residuals_and_predictions(y_true, y_pred, model_name):
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_pred, residuals, alpha=0.5, color="#4C72B0")
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted Revenue (£)"); axes[0].set_ylabel("Residual"); axes[0].set_title(f"Residual Plot — {model_name}")
    axes[1].scatter(y_true, y_pred, alpha=0.5, color="#55A868")
    lims = [0, max(y_true.max(), y_pred.max())]
    axes[1].plot(lims, lims, color="red", linestyle="--", label="Perfect prediction")
    axes[1].set_xlabel("Actual Revenue (£)"); axes[1].set_ylabel("Predicted Revenue (£)")
    axes[1].set_title(f"Prediction vs Actual — {model_name}"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/08_residuals_predictions_{model_name}.png", dpi=110)
    plt.close()


def plot_learning_curve(model, X_train, y_train_log, model_name):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    train_sizes, train_scores, val_scores = learning_curve(model, X_train, y_train_log, cv=kf,
        scoring="neg_mean_absolute_error", train_sizes=np.linspace(0.2, 1.0, 6), n_jobs=-1)
    train_mae = -train_scores.mean(axis=1); val_mae = -val_scores.mean(axis=1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_mae, "o-", label="Training MAE (log)", color="#4C72B0")
    ax.plot(train_sizes, val_mae, "o-", label="Validation MAE (log)", color="#C44E52")
    ax.set_xlabel("Training Set Size"); ax.set_ylabel("MAE (log-space)"); ax.set_title(f"Learning Curve — {model_name}")
    ax.legend(); plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/09_learning_curve_{model_name}.png", dpi=110)
    plt.close()
    gap = val_mae[-1] - train_mae[-1]
    print(f"Final train/val MAE gap: {gap:.4f}")


if __name__ == "__main__":
    X_train = np.load("data/processed/X_train.npy"); y_train = np.load("data/processed/y_train.npy")
    X_test = np.load("data/processed/X_test.npy"); y_test = np.load("data/processed/y_test.npy")
    y_train_log = np.log1p(y_train)
    all_fitted = joblib.load("models/all_fitted_models.joblib")
    best_xgb = joblib.load("models/best_xgboost.joblib"); best_rf = joblib.load("models/best_random_forest.joblib")
    candidates = dict(all_fitted)
    candidates["XGBoost_Tuned"] = best_xgb; candidates["RandomForest_Tuned"] = best_rf
    results = []; predictions = {}
    for name, model in candidates.items():
        res = evaluate_model(model, X_test, y_test, name)
        predictions[name] = res.pop("y_pred")
        results.append(res)
    results_df = pd.DataFrame(results).sort_values("MAE")
    print(results_df.to_string(index=False))
    results_df.to_csv("outputs/reports/final_model_comparison.csv", index=False)
    best_model_name = results_df.iloc[0]["Model"]
    print(f"\nBest model on test set: {best_model_name}")
    plot_residuals_and_predictions(y_test, predictions[best_model_name], best_model_name)
    plot_learning_curve(candidates[best_model_name], X_train, y_train_log, best_model_name)
    joblib.dump(candidates[best_model_name], "models/final_model.joblib")
    print("Saved final model.")
