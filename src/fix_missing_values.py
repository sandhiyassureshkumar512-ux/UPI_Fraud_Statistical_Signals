
import pandas as pd

# Load UPI dataset
df = pd.read_csv("data/upi_transactions.csv")

print("Original records:", len(df))

# Check missing values before processing
print("\nMissing values before:")
print(df.isnull().sum())

# Preserve the meaning of missing loan types
df.loc[df["has_loan"] == 0, "loan_type"] = "No_Loan"

df.loc[
    (df["has_loan"] == 1) & (df["loan_type"].isna()),
    "loan_type"
] = "Unknown"

# Verify missing values
print("\nMissing values after:")
print(df.isnull().sum())

# Verify loan type distribution
print("\nLoan type distribution:")
print(df["loan_type"].value_counts())

# Verify fraud distribution
print("\nFraud distribution:")
print(df["is_fraud"].value_counts())

print("\nTotal records after processing:", len(df))

# Save new dataset without overwriting old dataset
df.to_csv(
    "data/upi_transactions_cleaned_v2.csv",
    index=False
)

print("\nNew dataset saved successfully!")
print("Path: data/upi_transactions_cleaned_v2.csv")
