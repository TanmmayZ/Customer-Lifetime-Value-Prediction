import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
import shap

PLOT_DIR = "outputs/plots"


def load_everything():
    model = joblib.load("models/final_model.joblib")
    feature_names = joblib.load("models/feature_names.joblib")
    X_test = np.load("data/processed/X_test.npy")
    test_df = pd.read_csv("data/processed/test_table.csv")
    return model, feature_names, X_test, test_df


def global_explanations(model, X_test, feature_names):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    shap_values.feature_names = feature_names
    plt.figure(figsize=(8, 6))
    shap.plots.bar(shap_values, show=False, max_display=12)
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/10_shap_global_importance.png", dpi=110); plt.close()
    plt.figure(figsize=(8, 6))
    shap.plots.beeswarm(shap_values, show=False, max_display=12)
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/11_shap_summary_beeswarm.png", dpi=110); plt.close()
    return explainer, shap_values


def local_explanation(shap_values, test_df, customer_index=0):
    customer_id = test_df.iloc[customer_index]["CustomerID"]
    plt.figure(figsize=(8, 6))
    shap.plots.waterfall(shap_values[customer_index], show=False, max_display=12)
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/12_shap_waterfall_customer_{customer_id}.png", dpi=110); plt.close()


def dependence_plot(shap_values, feature_names, top_feature):
    plt.figure(figsize=(8, 6))
    shap.plots.scatter(shap_values[:, top_feature], show=False)
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/13_shap_dependence_{top_feature}.png", dpi=110); plt.close()


if __name__ == "__main__":
    model, feature_names, X_test, test_df = load_everything()
    explainer, shap_values = global_explanations(model, X_test, feature_names)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    top_feature = feature_names[np.argmax(mean_abs_shap)]
    print(f"Top global feature: {top_feature}")
    local_explanation(shap_values, test_df, customer_index=0)
    dependence_plot(shap_values, feature_names, top_feature)
    print("SHAP plots saved.")
