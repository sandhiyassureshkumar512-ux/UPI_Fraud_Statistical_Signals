
import pandas as pd

# Load both datasets
original = pd.read_csv(
    "data/indian_banking_transactions.csv"
)

cleaned = pd.read_csv(
    "data/upi_transactions_cleaned.csv"
)

def analyze(name, df):
    print(f"\n===== {name} =====")

    print("Total records:", len(df))
    print("Total columns:", len(df.columns))

    print("\nFraud distribution:")
    print(df["is_fraud"].value_counts())

    print("\nFraud percentage:")
    print(
        df["is_fraud"].value_counts(normalize=True) * 100
    )

    print("\nMissing values:", df.isnull().sum().sum())

    print(
        "Duplicate records:",
        df.duplicated().sum()
    )

    print("\nColumn names:")
    print(df.columns.tolist())


analyze("ORIGINAL DATASET", original)

analyze("CLEANED DATASET", cleaned)

print("\n===== DATASET COMPARISON =====")

print("Original shape:", original.shape)
print("Cleaned shape:", cleaned.shape)

print("\nVerification completed!")
