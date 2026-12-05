import pandas as pd

df = pd.read_csv("data/upi_transactions.csv")

print("DATASET SHAPE:")
print(df.shape)

print("\nIS_FRAUD VALUES:")
print(df["is_fraud"].value_counts(dropna=False))

print("\nIS_FRAUD PERCENTAGE:")
print(df["is_fraud"].value_counts(normalize=True) * 100)

print("\nMISSING VALUES:")
print(df["is_fraud"].isnull().sum())