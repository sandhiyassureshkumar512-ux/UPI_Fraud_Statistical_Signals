
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

# 1. Load dataset
df = pd.read_csv("data/upi_transactions_cleaned.csv")

print("Dataset:", df.shape)

# 2. Separate features and target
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

# 3. Identify feature types
categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCategorical features:", categorical_features)
print("\nNumeric features:", numeric_features)

# 4. Preprocessing
preprocessor = ColumnTransformer([
    (
        "categorical",
        OneHotEncoder(handle_unknown="ignore"),
        categorical_features
    ),
    (
        "numeric",
        "passthrough",
        numeric_features
    )
])

# 5. Random Forest with class balancing
rf = RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", rf)
])

# 6. Split: 60% train, 20% validation, 20% test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# 7. Train model
print("\nTraining Random Forest V3...")
model.fit(X_train, y_train)

# 8. Validation probabilities
val_prob = model.predict_proba(X_val)[:, 1]

# 9. Find best threshold using validation F1
precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_prob
)

f1_scores = (
    2 * precision[:-1] * recall[:-1] /
    (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

print("\n===== VALIDATION RESULTS =====")
print("Best threshold:", best_threshold)
print("Validation Precision:", precision[best_index])
print("Validation Recall:", recall[best_index])
print("Validation F1:", f1_scores[best_index])

# 10. Evaluate on untouched test data
test_prob = model.predict_proba(X_test)[:, 1]

test_pred = (
    test_prob >= best_threshold
).astype(int)

print("\n===== RANDOM FOREST V3 TEST RESULTS =====")

print("Accuracy:", accuracy_score(y_test, test_pred))
print("Precision:", precision_score(y_test, test_pred, zero_division=0))
print("Recall:", recall_score(y_test, test_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, test_pred, zero_division=0))
print("PR-AUC:", average_precision_score(y_test, test_prob))
print("ROC-AUC:", roc_auc_score(y_test, test_prob))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, test_pred))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    test_pred,
    zero_division=0
))

# 11. Save model and threshold
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "threshold": float(best_threshold)
    },
    "models/rf_fraud_model_v3.joblib"
)

print("\nModel V3 saved successfully!")
print("Path: models/rf_fraud_model_v3.joblib")
print("Threshold:", best_threshold)
