
import pandas as pd

# Load dataset
df = pd.read_csv("data/upi_transactions.csv")

# Clean fraud labels
df["is_fraud"] = pd.to_numeric(
    df["is_fraud"], errors="coerce"
)

df = df.dropna(subset=["is_fraud"])
df["is_fraud"] = df["is_fraud"].astype(int)

# Handle loan_type missing values
df["loan_type"] = df["loan_type"].fillna("Unknown")

# Identify customers without loans
df.loc[
    df["has_loan"] == 0,
    "loan_type"
] = "No Loan"

# Check missing values
print("\n===== MISSING VALUES AFTER CLEANING =====")
print(df.isnull().sum())

# Check loan distribution
print("\n===== LOAN TYPE DISTRIBUTION =====")
print(df["loan_type"].value_counts())

# Fraud distribution
print("\n===== FRAUD DISTRIBUTION =====")
print(df["is_fraud"].value_counts())

# Save cleaned dataset
df.to_csv(
    "data/upi_transactions_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
print("Total records:", len(df))
