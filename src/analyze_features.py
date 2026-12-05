
import pandas as pd
import joblib

from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

# Load test-ready dataset
df = pd.read_csv("data/upi_transactions_cleaned.csv")

# Features and target
X = df.drop(columns=[
    "is_fraud",
    "transaction_id",
    "customer_id",
    "transaction_date",
    "transaction_time",
    "transaction_type",
    "transaction_status"
], errors="ignore")

y = df["is_fraud"]

# Load trained V3 model
saved = joblib.load("models/rf_fraud_model_v3.joblib")
model = saved["model"]

# Recreate the same test split
from sklearn.model_selection import train_test_split

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Baseline PR-AUC
probabilities = model.predict_proba(X_test)[:, 1]

print("\n===== BASELINE ANALYSIS =====")
print("Fraud percentage:", y_test.mean() * 100)
print("Baseline PR-AUC:", y_test.mean())
print(
    "Model PR-AUC:",
    average_precision_score(y_test, probabilities)
)

# Permutation feature importance
print("\nAnalyzing feature importance...")

result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="average_precision",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

importance = pd.DataFrame({
    "feature": X.columns,
    "importance_mean": result.importances_mean,
    "importance_std": result.importances_std
})

importance = importance.sort_values(
    by="importance_mean",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance.to_string(index=False))

print("\nFeature analysis completed!")
