
import pandas as pd

df = pd.read_csv("data/upi_transactions.csv")

df["is_fraud"] = pd.to_numeric(
    df["is_fraud"], errors="coerce"
)

df = df.dropna(subset=["is_fraud"])
df["is_fraud"] = df["is_fraud"].astype(int)

print("\n===== DATASET INFORMATION =====")

print("Total records:", len(df))
print("\nFraud distribution:")
print(df["is_fraud"].value_counts())

print("\nFraud percentage:")
print(df["is_fraud"].value_counts(normalize=True) * 100)

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== NUMERIC FEATURE COMPARISON =====")

numeric = df.select_dtypes(include="number")

print(
    numeric.groupby("is_fraud").mean().T
)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())
print("\n===== CATEGORICAL FRAUD ANALYSIS =====")

categorical_columns = [
    "account_type",
    "transaction_type",
    "transaction_direction",
    "merchant_category",
    "transaction_status",
    "channel",
    "kyc_status",
    "loan_type"
]

for col in categorical_columns:
    print(f"\n--- {col} ---")

    result = (
        df.groupby(col, dropna=False)["is_fraud"]
        .agg(["count", "sum", "mean"])
    )

    result["fraud_percentage"] = result["mean"] * 100

    result = result.drop(columns=["mean"])

    print(result.sort_values(
        "fraud_percentage",
        ascending=False
    ))
    print("\n===== NUMERIC FEATURE COMPARISON =====")
print(df.groupby("is_fraud").mean(numeric_only=True).T)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum().sort_values(ascending=False))

print("\n===== LOAN TYPE MISSING ANALYSIS =====")

print("\nHas Loan Distribution:")
print(df["has_loan"].value_counts())

print("\nLoan Type Missing vs Has Loan:")
print(
    pd.crosstab(
        df["has_loan"],
        df["loan_type"].isna(),
        margins=True
    )
)

print("\nLoan Type Distribution:")
print(df["loan_type"].value_counts(dropna=False))

print("\nMissing Loan Type Percentage:")
print(
    df["loan_type"].isnull().mean() * 100
)

print("\n===== INCONSISTENT LOAN RECORDS =====")

# Records where loan exists but loan type is missing
inconsistent = df[
    (df["has_loan"] == 1) &
    (df["loan_type"].isna())
]

print("Inconsistent records:", len(inconsistent))

print("\nFraud distribution:")
print(inconsistent["is_fraud"].value_counts())

print("\nFraud percentage:")
print(
    inconsistent["is_fraud"].value_counts(normalize=True) * 100
)

print("\n===== LOAN TYPE VS FRAUD =====")

print(
    df.groupby("loan_type", dropna=False)["is_fraud"]
    .agg(["count", "sum", "mean"])
)
