
import pandas as pd

# Load UPI dataset
df = pd.read_csv("data/upi_transactions.csv")

print("=" * 50)
print("UPI FRAUD RATE ANALYSIS")
print("=" * 50)

# 1. Fraud rate by transaction direction
print("\n1. FRAUD RATE BY DIRECTION")

direction_rate = df.groupby("transaction_direction")["is_fraud"].agg(
    ["count", "sum", "mean"]
)

direction_rate.columns = ["Total", "Fraud_Count", "Fraud_Rate"]

direction_rate["Fraud_Rate"] *= 100

print(direction_rate.round(2))


# 2. Fraud rate by merchant category
print("\n2. FRAUD RATE BY MERCHANT CATEGORY")

merchant_rate = df.groupby("merchant_category")["is_fraud"].agg(
    ["count", "sum", "mean"]
)

merchant_rate.columns = ["Total", "Fraud_Count", "Fraud_Rate"]

merchant_rate["Fraud_Rate"] *= 100

print(merchant_rate.sort_values(
    "Fraud_Rate", ascending=False
).round(2))


# 3. Fraud rate by transaction hour
print("\n3. FRAUD RATE BY TRANSACTION HOUR")

hour_rate = df.groupby("transaction_hour")["is_fraud"].agg(
    ["count", "sum", "mean"]
)

hour_rate.columns = ["Total", "Fraud_Count", "Fraud_Rate"]

hour_rate["Fraud_Rate"] *= 100

print(hour_rate.round(2))


# 4. Fraud rate by transaction amount
print("\n4. FRAUD RATE BY AMOUNT RANGE")

df["amount_range"] = pd.cut(
    df["transaction_amount"],
    bins=[0, 500, 1000, 5000, 10000, float("inf")],
    labels=["0-500", "500-1000", "1000-5000",
            "5000-10000", "Above 10000"]
)

amount_rate = df.groupby(
    "amount_range", observed=False
)["is_fraud"].agg(["count", "sum", "mean"])

amount_rate.columns = ["Total", "Fraud_Count", "Fraud_Rate"]

amount_rate["Fraud_Rate"] *= 100

print(amount_rate.round(2))


# Save analysis results
direction_rate.to_csv("reports/direction_fraud_rate.csv")
merchant_rate.to_csv("reports/merchant_fraud_rate.csv")
hour_rate.to_csv("reports/hour_fraud_rate.csv")
amount_rate.to_csv("reports/amount_fraud_rate.csv")

print("\nALL FRAUD RATE REPORTS SAVED SUCCESSFULLY!")
