
import pandas as pd

# Load UPI dataset
df = pd.read_csv("data/upi_transactions.csv")

print("\n===== LOAN MISSING ANALYSIS =====")

# Check loan status
print("\nHAS LOAN DISTRIBUTION")
print(df["has_loan"].value_counts())

# Missing loan type by loan status
print("\nLOAN TYPE MISSING BY HAS_LOAN")
print(pd.crosstab(
    df["has_loan"],
    df["loan_type"].isnull(),
    margins=True
))

# Fraud distribution by loan status
print("\nFRAUD RATE BY HAS_LOAN")
print(
    df.groupby("has_loan")["is_fraud"]
    .agg(["count", "sum", "mean"])
)

# Loan type distribution
print("\nLOAN TYPE DISTRIBUTION")
print(df["loan_type"].value_counts(dropna=False))

# Fraud rate by loan type
print("\nFRAUD RATE BY LOAN TYPE")
print(
    df.groupby("loan_type", dropna=False)["is_fraud"]
    .agg(["count", "sum", "mean"])
)

print("\nLOAN ANALYSIS COMPLETED!")
