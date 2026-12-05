
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/upi_transactions_cleaned_v2.csv")

print("Original dataset shape:", df.shape)

# 1. Amount to balance ratio
df["amount_balance_ratio"] = (
    df["transaction_amount"] /
    (df["account_balance"].abs() + 1)
)

# 2. High amount transaction
amount_limit = df["transaction_amount"].quantile(0.95)

df["is_high_amount"] = (
    df["transaction_amount"] > amount_limit
).astype(int)

# 3. Night transaction
df["is_night_transaction"] = (
    (df["transaction_hour"] >= 22) |
    (df["transaction_hour"] <= 5)
).astype(int)

# 4. Low account balance
balance_limit = df["account_balance"].quantile(0.10)

df["is_low_balance"] = (
    df["account_balance"] < balance_limit
).astype(int)

# 5. Weekend transaction
df["transaction_date"] = pd.to_datetime(
    df["transaction_date"],
    errors="coerce"
)

df["is_weekend"] = (
    df["transaction_date"].dt.dayofweek >= 5
).astype(int)

# Check new features
new_features = [
    "amount_balance_ratio",
    "is_high_amount",
    "is_night_transaction",
    "is_low_balance",
    "is_weekend"
]

print("\nNEW FEATURES CREATED")

print(df[new_features].head(10))

print("\nFEATURE SUMMARY")

print(df[new_features].describe())

print("\nMissing values:", df.isnull().sum().sum())

# Save engineered dataset
df.to_csv(
    "data/upi_transactions_features.csv",
    index=False
)

print("\nFeature engineering completed!")
print("Saved: data/upi_transactions_features.csv")
