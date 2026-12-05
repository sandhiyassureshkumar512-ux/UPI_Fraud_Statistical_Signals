
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
df = pd.read_csv("data/upi_transactions.csv")

# Create image folder
os.makedirs("images", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Fraud distribution
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="is_fraud")

plt.title("UPI Fraud Distribution")
plt.xlabel("Fraud (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.savefig("images/fraud_distribution.png")
plt.show()


# 2. Fraud rate by merchant category
merchant_rate = df.groupby(
    "merchant_category"
)["is_fraud"].mean() * 100

plt.figure(figsize=(12, 6))

merchant_rate.sort_values().plot(kind="bar")

plt.title("Fraud Rate by Merchant Category")
plt.xlabel("Merchant Category")
plt.ylabel("Fraud Rate (%)")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("images/merchant_fraud_rate.png")
plt.show()


# 3. Fraud rate by transaction hour
hour_rate = df.groupby(
    "transaction_hour"
)["is_fraud"].mean() * 100

plt.figure(figsize=(10, 5))

hour_rate.plot(kind="line", marker="o")

plt.title("Fraud Rate by Transaction Hour")
plt.xlabel("Transaction Hour")
plt.ylabel("Fraud Rate (%)")
plt.xticks(range(24))

plt.tight_layout()
plt.savefig("images/hourly_fraud_rate.png")
plt.show()


# 4. Transaction amount comparison
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="is_fraud",
    y="transaction_amount"
)

plt.title("Transaction Amount vs Fraud")
plt.xlabel("Fraud (0 = Genuine, 1 = Fraud)")
plt.ylabel("Transaction Amount")

plt.savefig("images/amount_comparison.png")
plt.show()

print("ALL VISUALIZATIONS CREATED SUCCESSFULLY!")
