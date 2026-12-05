"""
Phase 4: Pattern Analysis - UPI Fraud Statistical Signals

Run from the project root:
    python src/pattern_analysis.py

Uses only columns available in upi_transactions_features.csv.
Creates summary CSV files in data/ and charts in images/.
"""

from pathlib import Path
import warnings

import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "upi_transactions_features.csv"
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = PROJECT_ROOT / "images"

DATA_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def save_bar_chart(data, x_col, y_col, title, xlabel, ylabel, filename,
                   rotate=30, top_n=None):
    """Save a simple bar chart from a summary DataFrame."""
    plot_data = data.copy()
    if top_n is not None:
        plot_data = plot_data.head(top_n)

    if plot_data.empty:
        print(f"Skipping {filename}: no data available.")
        return

    plt.figure(figsize=(11, 6))
    plt.bar(plot_data[x_col].astype(str), plot_data[y_col])
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotate, ha="right")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / filename, dpi=300)
    plt.close()


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Check that data/upi_transactions_features.csv exists."
        )

    df = pd.read_csv(DATA_FILE)
    print("Dataset loaded:", df.shape)

    required = ["is_fraud", "transaction_amount"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing from dataset: {missing}")

    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")
    df["transaction_amount"] = pd.to_numeric(
        df["transaction_amount"], errors="coerce"
    )
    df = df.dropna(subset=["is_fraud", "transaction_amount"]).copy()
    df["is_fraud"] = df["is_fraud"].astype(int)

    print("\nFraud distribution:")
    print(df["is_fraud"].value_counts().sort_index())

    # 1. Transaction amount vs fraud
    amount_bins = [0, 500, 1000, 2000, 5000, 10000, float("inf")]
    amount_labels = [
        "0-500", "501-1000", "1001-2000",
        "2001-5000", "5001-10000", "Above 10000"
    ]
    df["amount_range"] = pd.cut(
        df["transaction_amount"],
        bins=amount_bins,
        labels=amount_labels,
        include_lowest=True
    )

    amount_summary = (
        df.groupby("amount_range", observed=False)
        .agg(
            transaction_count=("is_fraud", "size"),
            fraud_count=("is_fraud", "sum"),
            fraud_rate=("is_fraud", "mean"),
            average_amount=("transaction_amount", "mean")
        )
        .reset_index()
    )
    amount_summary["fraud_percentage"] = amount_summary["fraud_rate"] * 100
    amount_summary.to_csv(DATA_DIR / "amount_vs_fraud.csv", index=False)

    save_bar_chart(
        amount_summary, "amount_range", "fraud_percentage",
        "Fraud Percentage by Transaction Amount",
        "Transaction amount range", "Fraud percentage",
        "amount_vs_fraud.png", rotate=25
    )

    # 2. Time of day vs fraud
    if "transaction_hour" in df.columns:
        df["transaction_hour"] = pd.to_numeric(
            df["transaction_hour"], errors="coerce"
        )
    elif "transaction_time" in df.columns:
        parsed_time = pd.to_datetime(
            df["transaction_time"].astype(str), errors="coerce"
        )
        df["transaction_hour"] = parsed_time.dt.hour
    else:
        df["transaction_hour"] = pd.NA

    df["time_period"] = pd.cut(
        df["transaction_hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["Night (00-05)", "Morning (06-11)",
                "Afternoon (12-17)", "Evening (18-23)"]
    )

    time_summary = (
        df.dropna(subset=["time_period"])
        .groupby("time_period", observed=False)
        .agg(
            transaction_count=("is_fraud", "size"),
            fraud_count=("is_fraud", "sum"),
            fraud_rate=("is_fraud", "mean")
        )
        .reset_index()
    )
    time_summary["fraud_percentage"] = time_summary["fraud_rate"] * 100
    time_summary.to_csv(DATA_DIR / "time_vs_fraud.csv", index=False)

    save_bar_chart(
        time_summary, "time_period", "fraud_percentage",
        "Fraud Percentage by Time of Day",
        "Time period", "Fraud percentage",
        "time_vs_fraud.png", rotate=15
    )

    # 3. Customer transaction frequency vs fraud
    if "customer_id" in df.columns:
        customer_summary = (
            df.groupby("customer_id")
            .agg(
                transaction_count=("transaction_id", "count")
                if "transaction_id" in df.columns
                else ("is_fraud", "size"),
                fraud_count=("is_fraud", "sum"),
                fraud_rate=("is_fraud", "mean")
            )
            .reset_index()
        )
        customer_summary["fraud_percentage"] = (
            customer_summary["fraud_rate"] * 100
        )
        customer_summary.to_csv(
            DATA_DIR / "customer_frequency_vs_fraud.csv", index=False
        )

        # Group customers by transaction frequency for comparison
        frequency_bins = [0, 1, 2, 3, 5, 10, float("inf")]
        frequency_labels = [
            "1", "2", "3", "4-5", "6-10", "Above 10"
        ]
        customer_summary["frequency_group"] = pd.cut(
            customer_summary["transaction_count"],
            bins=frequency_bins,
            labels=frequency_labels,
            include_lowest=True
        )
        frequency_summary = (
            customer_summary.groupby("frequency_group", observed=False)
            .agg(
                customer_count=("customer_id", "count"),
                fraud_customer_count=(
                    "fraud_count",
                    lambda values: int((values > 0).sum())
                ),
                average_fraud_rate=("fraud_rate", "mean")
            )
            .reset_index()
        )
        frequency_summary["fraud_percentage"] = (
            frequency_summary["average_fraud_rate"] * 100
        )
        frequency_summary.to_csv(
            DATA_DIR / "frequency_group_vs_fraud.csv", index=False
        )

        save_bar_chart(
            frequency_summary, "frequency_group", "fraud_percentage",
            "Fraud Percentage by Customer Transaction Frequency",
                        "Transactions per customer", "Average fraud percentage",
            "frequency_vs_fraud.png", rotate=15
        )
    else:
        print("customer_id not available; skipping customer frequency analysis.")

    # 4. Merchant category vs fraud
    if "merchant_category" in df.columns:
        merchant_summary = (
            df.groupby("merchant_category", dropna=False)
            .agg(
                transaction_count=("is_fraud", "size"),
                fraud_count=("is_fraud", "sum"),
                fraud_rate=("is_fraud", "mean")
            )
            .reset_index()
        )
        merchant_summary["fraud_percentage"] = (
            merchant_summary["fraud_rate"] * 100
        )
        merchant_summary = merchant_summary.sort_values(
            "fraud_percentage", ascending=False
        )
        merchant_summary.to_csv(
            DATA_DIR / "merchant_category_vs_fraud.csv", index=False
        )

        save_bar_chart(
            merchant_summary, "merchant_category", "fraud_percentage",
            "Fraud Percentage by Merchant Category",
            "Merchant category", "Fraud percentage",
            "merchant_category_vs_fraud.png", rotate=45
        )
    else:
        print("merchant_category not available; skipping merchant analysis.")

    # 5. Channel vs fraud
    if "channel" in df.columns:
        channel_summary = (
            df.groupby("channel", dropna=False)
            .agg(
                transaction_count=("is_fraud", "size"),
                fraud_count=("is_fraud", "sum"),
                fraud_rate=("is_fraud", "mean")
            )
            .reset_index()
        )
        channel_summary["fraud_percentage"] = (
            channel_summary["fraud_rate"] * 100
        )
        channel_summary = channel_summary.sort_values(
            "fraud_percentage", ascending=False
        )
        channel_summary.to_csv(DATA_DIR / "channel_vs_fraud.csv", index=False)

        save_bar_chart(
            channel_summary, "channel", "fraud_percentage",
            "Fraud Percentage by Transaction Channel",
            "Channel", "Fraud percentage",
            "channel_vs_fraud.png", rotate=30
        )
    else:
        print("channel not available; skipping channel analysis.")

    # 6. State vs fraud (additional available pattern)
    if "state" in df.columns:
        state_summary = (
            df.groupby("state", dropna=False)
            .agg(
                transaction_count=("is_fraud", "size"),
                fraud_count=("is_fraud", "sum"),
                fraud_rate=("is_fraud", "mean")
            )
            .reset_index()
        )
        state_summary["fraud_percentage"] = state_summary["fraud_rate"] * 100
        state_summary = state_summary.sort_values(
            "fraud_percentage", ascending=False
        )
        state_summary.to_csv(DATA_DIR / "state_vs_fraud.csv", index=False)

    # 7. Correlation heatmap for numeric fields, if matplotlib only is available
    numeric_columns = [
        column for column in [
            "transaction_amount", "account_balance", "credit_score",
            "emi_amount", "transaction_hour", "amount_balance_ratio",
            "is_high_amount", "is_night_transaction", "is_low_balance",
            "is_weekend", "is_fraud"
        ]
        if column in df.columns
    ]
    numeric_df = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    correlation = numeric_df.corr(numeric_only=True)
    correlation.to_csv(DATA_DIR / "fraud_correlation_matrix.csv")

    if not correlation.empty:
        plt.figure(figsize=(11, 8))
        image = plt.imshow(correlation, aspect="auto", vmin=-1, vmax=1)
        plt.colorbar(image, label="Correlation")
        plt.xticks(
            range(len(correlation.columns)),
            correlation.columns, rotation=45, ha="right"
        )
        plt.yticks(range(len(correlation.index)), correlation.index)
        plt.title("Correlation Heatmap of Numeric Features")
        plt.tight_layout()
        plt.savefig(IMAGE_DIR / "fraud_correlation_heatmap.png", dpi=300)
        plt.close()

    print("\n===== PHASE 4 PATTERN ANALYSIS COMPLETED =====")
    print("Summary CSV files saved in:", DATA_DIR)
    print("Charts saved in:", IMAGE_DIR)
    print("\nImportant: Compare fraud percentages along with transaction counts.")
    print("A high percentage from a very small group may not be reliable.")
    print("Device changes and account age cannot be tested because those")
    print("columns are not present in the current dataset.")


if __name__ == "__main__":
    main()
