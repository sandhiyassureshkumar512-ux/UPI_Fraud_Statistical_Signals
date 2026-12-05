
import pandas as pd

# Load UPI dataset
df = pd.read_csv("data/upi_transactions.csv")

print("UPI FRAUD STATISTICAL SIGNAL ANALYSIS")
print("=" * 50)

# Compare genuine and fraudulent transactions
print("\nSTATISTICAL SUMMARY")
print(df.groupby("is_fraud")[
    ["transaction_amount",
     "account_balance",
     "credit_score",
     "transaction_hour"]
].agg(["mean", "median", "std"]))

# Transaction amount analysis
print("\nAVERAGE TRANSACTION AMOUNT")
print(df.groupby("is_fraud")["transaction_amount"].mean())

# Transaction hour analysis
print("\nTRANSACTION HOUR ANALYSIS")
print(df.groupby("is_fraud")["transaction_hour"].mean())

# Transaction direction analysis
print("\nTRANSACTION DIRECTION")
print(pd.crosstab(df["transaction_direction"], df["is_fraud"]))

# Merchant category analysis
print("\nMERCHANT CATEGORY")
print(pd.crosstab(df["merchant_category"], df["is_fraud"]))

print("\nSTATISTICAL ANALYSIS COMPLETED!")
