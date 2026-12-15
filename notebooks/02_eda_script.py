import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_style("whitegrid")
PLOT_DIR = "outputs/plots"


def load_clean(path="data/processed/cleaned_transactions.csv"):
    return pd.read_csv(path, parse_dates=["InvoiceDate"])


def revenue_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df["Revenue"], bins=60, ax=axes[0], color="#4C72B0")
    axes[0].set_title("Line-Item Revenue Distribution"); axes[0].set_xlabel("Revenue (£)")
    sns.histplot(np.log1p(df["Revenue"]), bins=60, ax=axes[1], color="#55A868")
    axes[1].set_title("Log(1 + Revenue) Distribution"); axes[1].set_xlabel("log(1 + Revenue)")
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/01_revenue_distribution.png", dpi=110); plt.close()
    print(f"Revenue skewness: {df['Revenue'].skew():.2f}")


def top_customers(df, n=15):
    customer_revenue = df.groupby("CustomerID")["Revenue"].sum().sort_values(ascending=False)
    top = customer_revenue.head(n)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=top.values, y=top.index.astype(str), ax=ax, color="#C44E52", orient="h")
    ax.set_title(f"Top {n} Customers by Total Revenue"); ax.set_xlabel("Total Revenue (£)")
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/02_top_customers.png", dpi=110); plt.close()
    total_rev = df["Revenue"].sum()
    top10_n = max(1, int(0.10 * customer_revenue.shape[0]))
    print(f"Top 10% customers generate {customer_revenue.head(top10_n).sum()/total_rev*100:.1f}% of revenue")


def country_analysis(df, n=10):
    country_revenue = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False).head(n)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=country_revenue.values, y=country_revenue.index, ax=ax, color="#8172B2", orient="h")
    ax.set_title(f"Top {n} Countries by Revenue"); ax.set_xlabel("Total Revenue (£)")
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/03_country_revenue.png", dpi=110); plt.close()
    print(f"Top country share: {country_revenue.iloc[0]/df['Revenue'].sum()*100:.1f}%")


def monthly_sales_trend(df):
    monthly = df.set_index("InvoiceDate").resample("ME")["Revenue"].sum()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    monthly.plot(ax=ax, marker="o", color="#4C72B0")
    ax.set_title("Monthly Revenue Trend"); ax.set_ylabel("Revenue (£)"); ax.set_xlabel("Month")
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/04_monthly_trend.png", dpi=110); plt.close()


def purchase_frequency_and_aov(df):
    order_level = df.groupby(["CustomerID", "Invoice"])["Revenue"].sum().reset_index()
    orders_per_customer = order_level.groupby("CustomerID")["Invoice"].nunique()
    aov = order_level["Revenue"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(orders_per_customer, bins=30, ax=axes[0], color="#4C72B0")
    axes[0].set_title("Purchase Frequency (Orders per Customer)"); axes[0].set_xlabel("Number of Orders")
    sns.boxplot(x=aov, ax=axes[1], color="#55A868")
    axes[1].set_title("Average Order Value — Box Plot"); axes[1].set_xlabel("Order Value (£)")
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/05_frequency_aov.png", dpi=110); plt.close()
    print(f"Mean AOV: £{aov.mean():.2f} | Median AOV: £{aov.median():.2f}")


def customer_activity_over_time(df):
    first_purchase = df.groupby("CustomerID")["InvoiceDate"].min()
    last_purchase = df.groupby("CustomerID")["InvoiceDate"].max()
    tenure_days = (last_purchase - first_purchase).dt.days
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(tenure_days, bins=40, color="#C44E52", ax=ax)
    ax.set_title("Customer Tenure (Days Between First and Last Purchase)"); ax.set_xlabel("Tenure (days)")
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/06_customer_tenure.png", dpi=110); plt.close()


def correlation_heatmap(df):
    order_level = df.groupby(["CustomerID", "Invoice"]).agg(
        Revenue=("Revenue", "sum"), Quantity=("Quantity", "sum"),
        UnitPrice=("UnitPrice", "mean"), LineItems=("StockCode", "count"),
    ).reset_index()
    customer_level = order_level.groupby("CustomerID").agg(
        TotalRevenue=("Revenue", "sum"), AvgOrderValue=("Revenue", "mean"),
        TotalOrders=("Invoice", "count"), AvgQuantity=("Quantity", "mean"),
        AvgLineItems=("LineItems", "mean"),
    )
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(customer_level.corr(), annot=True, cmap="coolwarm", center=0, ax=ax, fmt=".2f")
    ax.set_title("Correlation Heatmap — Customer-Level Aggregates")
    plt.tight_layout(); plt.savefig(f"{PLOT_DIR}/07_correlation_heatmap.png", dpi=110); plt.close()


def run_full_eda(filepath="data/processed/cleaned_transactions.csv"):
    df = load_clean(filepath)
    revenue_distribution(df)
    top_customers(df)
    country_analysis(df)
    monthly_sales_trend(df)
    purchase_frequency_and_aov(df)
    customer_activity_over_time(df)
    correlation_heatmap(df)
    print("All EDA plots saved.")


if __name__ == "__main__":
    run_full_eda()
