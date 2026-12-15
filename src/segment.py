import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib

PLOT_DIR = "outputs/plots"


def assign_segments(predicted_clv):
    p50 = predicted_clv.quantile(0.50); p80 = predicted_clv.quantile(0.80); p95 = predicted_clv.quantile(0.95)
    def _label(value):
        if value >= p95: return "VIP"
        elif value >= p80: return "High Value"
        elif value >= p50: return "Medium Value"
        else: return "Low Value"
    return predicted_clv.apply(_label)


def plot_segment_distribution(segment_df):
    order = ["Low Value", "Medium Value", "High Value", "VIP"]
    counts = segment_df["Segment"].value_counts().reindex(order)
    revenue_share = segment_df.groupby("Segment")["PredictedCLV"].sum().reindex(order)
    revenue_share_pct = revenue_share / revenue_share.sum() * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#8FA8C7", "#4C72B0", "#C44E52", "#D4AF37"]
    axes[0].bar(order, counts.values, color=colors); axes[0].set_title("Customer Count by Segment")
    for i, v in enumerate(counts.values): axes[0].text(i, v + 2, str(v), ha="center")
    axes[1].bar(order, revenue_share_pct.values, color=colors); axes[1].set_title("Predicted Revenue Share by Segment")
    for i, v in enumerate(revenue_share_pct.values): axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center")
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/14_segment_distribution.png", dpi=110); plt.close()


if __name__ == "__main__":
    model = joblib.load("models/final_model.joblib")
    X_test = np.load("data/processed/X_test.npy")
    test_df = pd.read_csv("data/processed/test_table.csv")
    predicted_clv = np.clip(np.expm1(model.predict(X_test)), 0, None)
    segment_df = pd.DataFrame({"CustomerID": test_df["CustomerID"], "PredictedCLV": predicted_clv})
    segment_df["Segment"] = assign_segments(segment_df["PredictedCLV"])
    print(segment_df["Segment"].value_counts().reindex(["Low Value", "Medium Value", "High Value", "VIP"]))
    plot_segment_distribution(segment_df)
    segment_df.to_csv("outputs/reports/customer_segments.csv", index=False)
    print("Saved segments.")
