
import pandas as pd
import os

print("=" * 50)
print("UPI FRAUD STATISTICAL SIGNALS")
print("DATASET ANALYSIS")
print("=" * 50)

file_path = "data/indian_banking_transactions.csv"

if not os.path.exists(file_path):
    print("Dataset file not found!")
    raise SystemExit

# Load original dataset
df = pd.read_csv(file_path)

print("\nORIGINAL DATASET")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# Transaction type distribution
print("\nTRANSACTION TYPE DISTRIBUTION")
print(df["transaction_type"].value_counts(dropna=False))

# Original missing values
print("\nORIGINAL MISSING VALUES")
print(df.isnull().sum())

# Extract UPI transactions
upi_df = df[
    df["transaction_type"].astype(str).str.strip().str.upper() == "UPI"
].copy()

print("\nUPI TRANSACTION DATASET")
print("Total UPI transactions:", len(upi_df))

# Fraud distribution
print("\nUPI FRAUD DISTRIBUTION")
print(upi_df["is_fraud"].value_counts())

print("\nUPI FRAUD PERCENTAGE")
print(upi_df["is_fraud"].value_counts(normalize=True) * 100)

# Missing values in UPI dataset
print("\nUPI MISSING VALUES")
print(upi_df.isnull().sum())

print("\nUPI TOTAL MISSING VALUES:")
print(upi_df.isnull().sum().sum())

# Duplicate records
print("\nUPI DUPLICATE RECORDS")
print(upi_df.duplicated().sum())

# Save UPI dataset without deleting rows
output_path = "data/upi_transactions.csv"
upi_df.to_csv(output_path, index=False)

print("\nUPI DATASET SAVED SUCCESSFULLY!")
print("File:", output_path)

print("\nANALYSIS COMPLETED!")
