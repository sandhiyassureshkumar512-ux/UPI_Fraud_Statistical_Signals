
"""
Phase 6: Statistical Fraud Signals
UPI Fraud Statistical Signals Project

Run:
    python src/fraud_signals.py
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "upi_transactions_features.csv"
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = PROJECT_ROOT / "images"

DATA_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)


def main():

    print("\n===== PHASE 6: STATISTICAL FRAUD SIGNALS =====")

    # Load dataset
    df = pd.read_csv(DATA_FILE)

    print("Dataset loaded:", df.shape)

    # Convert columns
    df["transaction_amount"] = pd.to_numeric(
        df["transaction_amount"], errors="coerce"
    )

    df["transaction_hour"] = pd.to_numeric(
        df["transaction_hour"], errors="coerce"
    )

    df["is_fraud"] = pd.to_numeric(
        df["is_fraud"], errors="coerce"
    )

    df["transaction_time"] = pd.to_datetime(
        df["transaction_time"], format="mixed", errors="coerce"
    )

    df = df.dropna(
        subset=[
            "transaction_amount",
            "transaction_hour",
            "is_fraud",
            "customer_id"
        ]
    )

    df = df[df["is_fraud"].isin([0, 1])].copy()
    df["is_fraud"] = df["is_fraud"].astype(int)

    # ------------------------------------------------
    # SIGNAL 1: HIGH VALUE TRANSACTIONS
    # ------------------------------------------------

    high_threshold = df["transaction_amount"].quantile(0.95)

    df["high_value_signal"] = (
        df["transaction_amount"] >= high_threshold
    )

    high_value = df[df["high_value_signal"]]

    high_value_fraud = int(high_value["is_fraud"].sum())

    high_value_rate = (
        high_value_fraud / len(high_value) * 100
        if len(high_value) else 0
    )

    print("\n1. HIGH VALUE TRANSACTIONS")
    print("95th percentile threshold:", round(high_threshold, 2))
    print("Transactions:", len(high_value))
    print("Fraud count:", high_value_fraud)
    print("Fraud percentage:", round(high_value_rate, 3))

    # ------------------------------------------------
    # SIGNAL 2: RAPID TRANSACTION BURSTS
    # ------------------------------------------------

    burst_df = df.dropna(subset=["transaction_time"]).copy()

    burst_df = burst_df.sort_values(
        ["customer_id", "transaction_time"]
    )

    burst_df["previous_time"] = (
        burst_df.groupby("customer_id")["transaction_time"].shift(1)
    )

    burst_df["time_difference_seconds"] = (
        burst_df["transaction_time"] -
        burst_df["previous_time"]
    ).dt.total_seconds()

    # Two or more transactions within 5 minutes
    burst_df["rapid_burst_signal"] = (
        burst_df["time_difference_seconds"].between(0, 300)
    )

    burst_transactions = burst_df[
        burst_df["rapid_burst_signal"]
    ]

    burst_fraud = int(
        burst_transactions["is_fraud"].sum()
    )

    burst_rate = (
        burst_fraud / len(burst_transactions) * 100
        if len(burst_transactions) else 0
    )

    print("\n2. RAPID TRANSACTION BURSTS")
    print("Time window: 5 minutes")
    print("Rapid transactions:", len(burst_transactions))
    print("Fraud count:", burst_fraud)
    print("Fraud percentage:", round(burst_rate, 3))

    # ------------------------------------------------
    # SIGNAL 3: LATE NIGHT TRANSACTIONS
    # ------------------------------------------------

    df["late_night_signal"] = (
        df["transaction_hour"].between(0, 5)
    )

    night_df = df[df["late_night_signal"]]

    night_fraud = int(night_df["is_fraud"].sum())

    night_rate = (
        night_fraud / len(night_df) * 100
        if len(night_df) else 0
    )

    print("\n3. LATE NIGHT TRANSACTIONS")
    print("Night transactions:", len(night_df))
    print("Fraud count:", night_fraud)
    print("Fraud percentage:", round(night_rate, 3))

    # ------------------------------------------------
    # SIGNAL 4: MULTIPLE DEVICE CHANGES
    # ------------------------------------------------

    device_status = "Unavailable - device_id column missing"

    print("\n4. MULTIPLE DEVICE CHANGES")
    print(device_status)

    # ------------------------------------------------
    # SIGNAL 5: NEW ACCOUNTS MAKING LARGE PAYMENTS
    # ------------------------------------------------

    account_status = "Unavailable - account_age column missing"

    print("\n5. NEW ACCOUNT LARGE PAYMENTS")
    print(account_status)

    # ------------------------------------------------
    # FRAUD SIGNAL SUMMARY
    # ------------------------------------------------

    signal_summary = pd.DataFrame([
        {
            "signal": "High Value Transactions",
            "transaction_count": len(high_value),
            "fraud_count": high_value_fraud,
            "fraud_percentage": high_value_rate,
            "status": "Analyzed"
        },
        {
            "signal": "Rapid Transaction Bursts",
            "transaction_count": len(burst_transactions),
            "fraud_count": burst_fraud,
            "fraud_percentage": burst_rate,
            "status": "Analyzed"
        },
        {
            "signal": "Late Night Transactions",
            "transaction_count": len(night_df),
            "fraud_count": night_fraud,
            "fraud_percentage": night_rate,
            "status": "Analyzed"
        },
        {
            "signal": "Multiple Device Changes",
            "transaction_count": 0,
            "fraud_count": 0,
            "fraud_percentage": 0,
            "status": "Unavailable"
        },
        {
            "signal": "New Account Large Payments",
            "transaction_count": 0,
            "fraud_count": 0,
            "fraud_percentage": 0,
            "status": "Unavailable"
        }
    ])

    # Severity ranking based on observed fraud rates
    signal_summary["severity"] = "Not evaluated"

    available = signal_summary[
        signal_summary["status"] == "Analyzed"
    ].copy()

    available = available.sort_values(
        "fraud_percentage",
        ascending=False
    )

    severity_map = {}

    for rank, (_, row) in enumerate(
        available.iterrows(), start=1
    ):
        if rank == 1:
            severity_map[row["signal"]] = "High"
        elif rank == 2:
            severity_map[row["signal"]] = "Medium"
        else:
            severity_map[row["signal"]] = "Low"

    signal_summary["severity"] = signal_summary["signal"].map(
        severity_map
    ).fillna("Not evaluated")

    signal_summary.to_csv(
        DATA_DIR / "fraud_signal_report.csv",
        index=False
    )

    # ------------------------------------------------
    # VISUALIZATION 1: SIGNAL FRAUD RATES
    # ------------------------------------------------

    chart_data = signal_summary[
        signal_summary["status"] == "Analyzed"
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(
        chart_data["signal"],
        chart_data["fraud_percentage"]
    )

    plt.title("Fraud Percentage by Statistical Signal")
    plt.xlabel("Fraud Signal")
    plt.ylabel("Fraud Percentage (%)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "fraud_signal_comparison.png",
        dpi=300
    )

    plt.close()

    # ------------------------------------------------
    # VISUALIZATION 2: HIGH VALUE TRANSACTIONS
    # ------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.hist(
        df["transaction_amount"],
        bins=30
    )

    plt.axvline(
        high_threshold,
        linestyle="--",
        label="95th percentile threshold"
    )

    plt.title("UPI Transaction Amount Distribution")
    plt.xlabel("Transaction Amount")
    plt.ylabel("Transaction Count")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "high_value_transaction_signal.png",
        dpi=300
    )

    plt.close()

    print("\n===== PHASE 6 COMPLETED =====")
    print("Report saved: data/fraud_signal_report.csv")
    print("Charts saved in:", IMAGE_DIR)

    print("\nImportant:")
    print("Severity is ranked using observed fraud percentages.")
    print("Device changes and account age could not be analyzed.")
    print("Small groups should not be treated as reliable evidence.")


if __name__ == "__main__":
    main()
