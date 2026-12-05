
import pandas as pd

# Load feature dataset
df = pd.read_csv("data/upi_transactions_features.csv")

print("\n===== DESCRIPTIVE STATISTICAL ANALYSIS =====")

# 1. Basic statistical measures
print("\n===== STATISTICAL SUMMARY =====")

print(
    df[["transaction_amount", "account_balance"]]
    .describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
)

# 2. Mean
print("\n===== MEAN =====")
print(df[["transaction_amount", "account_balance"]].mean())

# 3. Median
print("\n===== MEDIAN =====")
print(df[["transaction_amount", "account_balance"]].median())

# 4. Standard deviation
print("\n===== STANDARD DEVIATION =====")
print(df[["transaction_amount", "account_balance"]].std())

# 5. Average transaction amount
print("\n===== AVERAGE TRANSACTION AMOUNT =====")
print(df["transaction_amount"].mean())

# 6. Average daily transaction frequency
df["transaction_date"] = pd.to_datetime(
    df["transaction_date"], errors="coerce"
)

daily_frequency = df.groupby(
    df["transaction_date"].dt.date
).size()

print("\n===== DAILY TRANSACTION FREQUENCY =====")
print("Average:", daily_frequency.mean())
print("Maximum:", daily_frequency.max())
print("Minimum:", daily_frequency.min())

# 7. Skewness analysis
print("\n===== SKEWNESS ANALYSIS =====")

for column in ["transaction_amount", "account_balance"]:
    skew_value = df[column].skew()

    print(column, ":", skew_value)

    if skew_value > 0.5:
        print("Positively skewed")
    elif skew_value < -0.5:
        print("Negatively skewed")
    else:
        print("Approximately symmetric")

print("\nDescriptive Statistical Analysis Completed!")
