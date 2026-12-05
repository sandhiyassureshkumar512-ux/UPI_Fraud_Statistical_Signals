
"""
Phase 5: Hypothesis Testing - UPI Fraud Statistical Signals

Run from project root:
    python src/hypothesis_testing.py

Method:
    Chi-Square Test of Independence
"""

from pathlib import Path

import pandas as pd
from scipy.stats import chi2_contingency

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "upi_transactions_features.csv"
DATA_DIR = PROJECT_ROOT / "data"

# Hypotheses
H0 = "Transaction amount has no significant relationship with fraud occurrence."
H1 = "Transaction amount has a significant relationship with fraud occurrence."

SIGNIFICANCE_LEVEL = 0.05


def main():

    print("\n===== PHASE 5: HYPOTHESIS TESTING =====")

    # Load dataset
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    print("Dataset loaded:", df.shape)

    # Check required columns
    required_columns = ["transaction_amount", "is_fraud"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Required column missing: {col}")

    # Clean required data
    df = df[required_columns].copy()

    df["transaction_amount"] = pd.to_numeric(
        df["transaction_amount"], errors="coerce"
    )

    df["is_fraud"] = pd.to_numeric(
        df["is_fraud"], errors="coerce"
    )

    df = df.dropna()

    df = df[
        (df["transaction_amount"] >= 0) &
        (df["is_fraud"].isin([0, 1]))
    ]

    df["is_fraud"] = df["is_fraud"].astype(int)

    # Create transaction amount groups
    bins = [-float("inf"), 500, 1000, 2000, 5000, 10000, float("inf")]

    labels = [
        "0-500",
        "501-1000",
        "1001-2000",
        "2001-5000",
        "5001-10000",
        "Above 10000"
    ]

    df["amount_range"] = pd.cut(
        df["transaction_amount"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    # Create contingency table
    contingency_table = pd.crosstab(
        df["amount_range"],
        df["is_fraud"]
    )

    contingency_table = contingency_table.reindex(
        index=labels,
        columns=[0, 1],
        fill_value=0
    )

    contingency_table.columns = ["Genuine", "Fraud"]

    print("\n===== CONTINGENCY TABLE =====")
    print(contingency_table)

    # Perform Chi-Square Test
    chi2, p_value, dof, expected = chi2_contingency(
        contingency_table
    )

    # Calculate Cramer's V effect size
    n = contingency_table.to_numpy().sum()
    min_dimension = min(contingency_table.shape) - 1

    cramers_v = (
        (chi2 / (n * min_dimension)) ** 0.5
        if min_dimension > 0 and n > 0
        else 0
    )

    # Decision
    if p_value < SIGNIFICANCE_LEVEL:
        decision = "Reject H0"
        conclusion = (
            "Transaction amount category has a statistically "
            "significant association with fraud occurrence."
        )
    else:
        decision = "Fail to reject H0"
        conclusion = (
            "There is insufficient statistical evidence of an "
            "association between transaction amount category "
            "and fraud occurrence."
        )

    # Business interpretation
    print("\n===== HYPOTHESES =====")
    print("H0:", H0)
    print("H1:", H1)

    print("\n===== CHI-SQUARE TEST RESULTS =====")
    print(f"Chi-Square Statistic : {chi2:.4f}")
    print(f"P-Value              : {p_value:.8f}")
    print(f"Degrees of Freedom   : {dof}")
    print(f"Significance Level   : {SIGNIFICANCE_LEVEL}")
    print(f"Cramer's V           : {cramers_v:.6f}")

    print("\n===== STATISTICAL DECISION =====")
    print(decision)
    print(conclusion)

    # Check expected frequencies
    print("\nMinimum expected frequency:",
          round(expected.min(), 2))

    if expected.min() < 5:
        print("WARNING: Some expected frequencies are below 5.")
    else:
        print("Chi-square expected-frequency condition: Passed.")

    print("\n===== BUSINESS INTERPRETATION =====")

    if p_value < SIGNIFICANCE_LEVEL:
        print(
            "Transaction amount groups show a statistically "
            "significant difference in their fraud distribution."
        )
        print(
            "Fraud teams can use transaction amount as one "
            "risk indicator along with other signals."
        )
    else:
        print(
            "Transaction amount alone does not show a "
            "statistically significant association with fraud."
        )

    print(
        "Statistical significance does not mean that transaction "
        "amount causes fraud."
    )

    # Save contingency table
    contingency_table.to_csv(
        DATA_DIR / "hypothesis_contingency_table.csv"
    )

    # Save test results
    results = pd.DataFrame([{
        "test": "Chi-Square Test of Independence",
        "chi_square_statistic": chi2,
        "p_value": p_value,
        "degrees_of_freedom": dof,
        "significance_level": SIGNIFICANCE_LEVEL,
        "cramers_v": cramers_v,
        "decision": decision,
        "conclusion": conclusion,
        "minimum_expected_frequency": expected.min()
    }])

    results.to_csv(
        DATA_DIR / "hypothesis_testing_results.csv",
        index=False
    )

    print("\n===== PHASE 5 COMPLETED =====")
    print("Results saved in:", DATA_DIR)
    print("1. hypothesis_testing_results.csv")
    print("2. hypothesis_contingency_table.csv")


if __name__ == "__main__":
    main()
