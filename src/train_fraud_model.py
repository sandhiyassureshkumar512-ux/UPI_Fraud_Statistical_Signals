
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    average_precision_score
)

# ================= LOAD DATA =================

df = pd.read_csv("data/upi_transactions.csv")

df["is_fraud"] = pd.to_numeric(
    df["is_fraud"], errors="coerce"
)

df = df.dropna(subset=["is_fraud"])
df["is_fraud"] = df["is_fraud"].astype(int)

X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

# Remove identifiers and potential target leakage
exclude_columns = [
    "transaction_id",
    "customer_id",
    "transaction_date",
    "transaction_time",
    "risk_score",
    "risk_level",
    "anomaly_status"
]

X = X.drop(
    columns=[
        col for col in exclude_columns
        if col in X.columns
    ]
)

# ================= PREPROCESSING =================

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ================= TRAIN TEST SPLIT =================

# ================= TRAIN VALIDATION TEST SPLIT =================

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.20,
    random_state=42,
    stratify=y_train_full
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ================= RANDOM FOREST =================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining Random Forest Model...")

model.fit(X_train, y_train)


# ================= THRESHOLD TUNING =================

print("\nFinding Best Fraud Detection Threshold...")

val_probabilities = model.predict_proba(X_val)[:, 1]

best_threshold = 0.5
best_f1 = -1

for threshold in np.arange(0.01, 0.51, 0.01):

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    current_f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    if current_f1 > best_f1:
        best_f1 = current_f1
        best_threshold = threshold

print("Best Threshold:", round(best_threshold, 2))
print("Validation F1 Score:", round(best_f1, 4))


# ================= TEST PREDICTION =================

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= best_threshold
).astype(int)


# ================= EVALUATION =================

print("\n===== MODEL PERFORMANCE =====")

print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 4))
print("PR-AUC:", round(average_precision_score(y_test, probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Genuine", "Fraud"],
    zero_division=0
))


# ================= SAVE MODEL =================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/fraud_model.pkl")
joblib.dump(best_threshold, "models/fraud_threshold.pkl")

print("\nModel saved successfully!")
print("Location: models/fraud_model.pkl")
print("Threshold saved: models/fraud_threshold.pkl")


# ================= SAVE MODEL =================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/fraud_model.pkl")

joblib.dump(
    best_threshold,
    "models/fraud_threshold.pkl"
)

print("\nModel saved successfully!")
print("Location: models/fraud_model.pkl")
print("Threshold saved: models/fraud_threshold.pkl")