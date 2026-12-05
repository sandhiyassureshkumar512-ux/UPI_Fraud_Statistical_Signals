
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Load dataset
df = pd.read_csv("data/upi_transactions_features.csv")

os.makedirs("images", exist_ok=True)

print("\n===== PHASE 3: OUTLIER DETECTION =====")

# 1. IQR Method - Transaction Amount
Q1 = df["transaction_amount"].quantile(0.25)
Q3 = df["transaction_amount"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df["amount_outlier"] = (
    (df["transaction_amount"] < lower_bound) |
    (df["transaction_amount"] > upper_bound)
).astype(int)

print("\n===== IQR ANALYSIS =====")
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)
print("Amount Outliers:", df["amount_outlier"].sum())

# 2. Z-Score Method
mean = df["transaction_amount"].mean()
std = df["transaction_amount"].std()

df["amount_zscore"] = (
    (df["transaction_amount"] - mean) / std
)

df["zscore_outlier"] = (
    df["amount_zscore"].abs() > 3
).astype(int)

print("\n===== Z-SCORE ANALYSIS =====")
print("Z-score Outliers:", df["zscore_outlier"].sum())

# 3. Customer Transaction Frequency
customer_frequency = (
    df.groupby("customer_id")
    .size()
    .reset_index(name="transaction_count")
)

freq_q1 = customer_frequency["transaction_count"].quantile(0.25)
freq_q3 = customer_frequency["transaction_count"].quantile(0.75)

freq_iqr = freq_q3 - freq_q1
freq_limit = freq_q3 + 1.5 * freq_iqr

customer_frequency["frequent_customer"] = (
    customer_frequency["transaction_count"] > freq_limit
).astype(int)

print("\n===== FREQUENCY ANALYSIS =====")
print("Average transactions per customer:",
      customer_frequency["transaction_count"].mean())

print("Frequency Upper Limit:", freq_limit)

print("Unusually Frequent Customers:",
      customer_frequency["frequent_customer"].sum())

print("\nTop 10 Frequent Customers:")
print(
    customer_frequency.sort_values(
        "transaction_count", ascending=False
    ).head(10)
)

# 4. Box Plot
plt.figure(figsize=(8, 5))
plt.boxplot(df["transaction_amount"])
plt.title("Transaction Amount - Box Plot")
plt.ylabel("Transaction Amount")
plt.savefig("images/transaction_boxplot.png")
plt.close()

# 5. Distribution Plot
plt.figure(figsize=(8, 5))
plt.hist(df["transaction_amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.savefig("images/transaction_distribution.png")
plt.close()

# 6. Fraud comparison among outliers
print("\n===== OUTLIER VS FRAUD ANALYSIS =====")

print(
    df.groupby("amount_outlier")["is_fraud"]
    .agg(["count", "sum", "mean"])
)

# Save results
df.to_csv("data/upi_outlier_analysis.csv", index=False)

customer_frequency.to_csv(
    "data/customer_frequency_analysis.csv",
    index=False
)

print("\n===== PHASE 3 COMPLETED =====")
print("Outlier analysis saved successfully!")
