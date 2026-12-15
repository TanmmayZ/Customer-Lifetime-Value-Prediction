import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N_CUSTOMERS = 800
N_TRANSACTIONS = 45000
COUNTRIES = ["United Kingdom", "Germany", "France", "EIRE", "Spain",
             "Netherlands", "Belgium", "Switzerland", "Portugal", "Australia"]
COUNTRY_WEIGHTS = [0.82, 0.03, 0.03, 0.025, 0.02, 0.02, 0.015, 0.015, 0.01, 0.015]
PRODUCTS = [
    ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 2.55),
    ("71053",  "WHITE METAL LANTERN", 3.39),
    ("84406B", "CREAM CUPID HEARTS COAT HANGER", 2.75),
    ("21730",  "GLASS STAR FROSTED T-LIGHT HOLDER", 4.25),
    ("22423",  "REGENCY CAKESTAND 3 TIER", 12.75),
    ("47566",  "PARTY BUNTING", 4.95),
    ("20725",  "LUNCH BAG RED RETROSPOT", 1.65),
    ("22720",  "SET OF 3 CAKE TINS PANTRY DESIGN", 4.95),
    ("21212",  "PACK OF 72 RETROSPOT CAKE CASES", 0.55),
    ("22383",  "LUNCH BAG SUKI DESIGN", 1.65),
]
customer_ids = rng.integers(12346, 12346 + N_CUSTOMERS, size=N_CUSTOMERS)
customer_ids = np.unique(customer_ids)
start_date = pd.Timestamp("2010-01-01")
end_date = pd.Timestamp("2011-12-09")
date_range_days = (end_date - start_date).days
rows = []
invoice_counter = 489434
for i in range(N_TRANSACTIONS):
    invoice_counter += 1 if rng.random() < 0.4 else 0
    invoice = str(invoice_counter)
    is_cancellation = rng.random() < 0.02
    if is_cancellation:
        invoice = "C" + invoice
    product = PRODUCTS[rng.integers(0, len(PRODUCTS))]
    stock_code, description, base_price = product
    quantity = int(rng.integers(1, 25))
    if is_cancellation:
        quantity = -quantity
    elif rng.random() < 0.01:
        quantity = -quantity
    unit_price = round(base_price * rng.uniform(0.9, 1.15), 2)
    if rng.random() < 0.005:
        unit_price = 0.0
    if rng.random() < 0.003:
        unit_price = -unit_price
    days_offset = int(rng.integers(0, date_range_days))
    seconds_offset = int(rng.integers(0, 86400))
    invoice_date = start_date + pd.Timedelta(days=days_offset, seconds=seconds_offset)
    if rng.random() < 0.08:
        customer_id = np.nan
    else:
        customer_id = float(customer_ids[rng.integers(0, len(customer_ids))])
    country = rng.choice(COUNTRIES, p=COUNTRY_WEIGHTS)
    rows.append({
        "Invoice": invoice, "StockCode": stock_code,
        "Description": description if rng.random() > 0.01 else np.nan,
        "Quantity": quantity, "InvoiceDate": invoice_date, "UnitPrice": unit_price,
        "CustomerID": customer_id, "Country": country,
    })
df = pd.DataFrame(rows)
dupe_sample = df.sample(frac=0.01, random_state=42)
df = pd.concat([df, dupe_sample], ignore_index=True)
df.to_csv("/home/claude/Customer-Lifetime-Value/data/raw/online_retail_II.csv", index=False)
print(f"Generated {len(df):,} rows -> data/raw/online_retail_II.csv")
