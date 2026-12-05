
"""Phase 7: Business Insights and Recommendations
Run: python src/business_insights.py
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

    print("\n===== PHASE 7: BUSINESS INSIGHTS =====")

    # Load dataset
    df = pd.read_csv(DATA_FILE)

    print("Dataset loaded:", df.shape)

    # Basic validation
    required = [
        "customer_id",
        "transaction_amount",
        "is_fraud",
        "transaction_hour",
        "is_high_amount",
        "is_night_transaction"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["transaction_amount"] = pd.to_numeric(
        df["transaction_amount"], errors="coerce"
    )
    df["is_fraud"] = pd.to_numeric(
        df["is_fraud"], errors="coerce"
    )

    df = df.dropna(subset=[
        "customer_id", "transaction_amount", "is_fraud"
    ])

    # Overall fraud insights
    total_transactions = len(df)
    total_fraud = int(df["is_fraud"].sum())
    total_legitimate = total_transactions - total_fraud

    fraud_percentage = (
        total_fraud / total_transactions * 100
        if total_transactions else 0
    )

    print("\n1. OVERALL FRAUD INSIGHTS")
    print("Total transactions:", total_transactions)
    print("Fraud transactions:", total_fraud)
    print("Legitimate transactions:", total_legitimate)
    print(f"Fraud percentage: {fraud_percentage:.3f}%")

    # Transaction amount insights
    high_amount = df[df["is_high_amount"] == 1]

    high_amount_fraud = int(high_amount["is_fraud"].sum())

    high_amount_fraud_percentage = (
        high_amount_fraud / len(high_amount) * 100
        if len(high_amount) else 0
    )

    # Night transaction insights
    night = df[
        df["transaction_hour"].between(0, 5)
    ]

    night_fraud = int(night["is_fraud"].sum())

    night_fraud_percentage = (
        night_fraud / len(night) * 100
        if len(night) else 0
    )

    print("\n2. TRANSACTION BEHAVIOUR")
    print("High amount transactions:", len(high_amount))
    print("High amount fraud:", high_amount_fraud)
    print(
        f"High amount fraud percentage: "
        f"{high_amount_fraud_percentage:.3f}%"
    )


    # Customer-level analysis
    customer_summary = (
        df.groupby("customer_id")
        .agg(
            transaction_count=("transaction_id", "count")
            if "transaction_id" in df.columns
            else ("is_fraud", "count"),
            fraud_count=("is_fraud", "sum"),
            total_amount=("transaction_amount", "sum"),
            average_amount=("transaction_amount", "mean")
        )
        .reset_index()
    )

    customer_summary["fraud_percentage"] = (
        customer_summary["fraud_count"]
        / customer_summary["transaction_count"] * 100
    )

    # Identify customers with at least one fraud-labelled transaction
    high_risk_customers = customer_summary[
        customer_summary["fraud_count"] > 0
    ].copy()

    high_risk_customers = high_risk_customers.sort_values(
        ["fraud_count", "fraud_percentage"],
        ascending=False
    )

    high_risk_customers.to_csv(
        DATA_DIR / "high_risk_customers.csv",
        index=False
    )

    print("\n3. CUSTOMER INSIGHTS")
    print("Total unique customers:", df["customer_id"].nunique())
    print("Customers with fraud-labelled transactions:",
          len(high_risk_customers))

    # Business insights report
    insights = pd.DataFrame([
        {
            "insight": "Overall Fraud",
            "transaction_count": total_transactions,
            "fraud_count": total_fraud,
            "fraud_percentage": fraud_percentage,
            "business_recommendation":
                "Monitor fraud trends and strengthen transaction monitoring."
        },
        {
            "insight": "High Amount Transactions",
            "transaction_count": len(high_amount),
            "fraud_count": high_amount_fraud,
            "fraud_percentage": high_amount_fraud_percentage,
            "business_recommendation":
                "Apply additional verification to unusually large payments."
        },
        {
            "insight": "Night Transactions",
            "transaction_count": len(night),
            "fraud_count": night_fraud,
            "fraud_percentage": night_fraud_percentage,
            "business_recommendation":
                "Monitor unusual late-night payment activity."
        }
    ])

    insights.to_csv(
        DATA_DIR / "business_insights.csv",
        index=False
    )

    # Business recommendations
    recommendations = pd.DataFrame([
        {
            "area": "Transaction Monitoring",
            "recommendation":
                "Monitor unusual transaction patterns continuously."
        },
        {
            "area": "High Value Payments",
            "recommendation":
                "Use additional verification for unusual high-value transfers."
        },
        {
            "area": "Night Transactions",
            "recommendation":
                "Flag unusual late-night activity for further review."
        },
        {
            "area": "Customer Monitoring",
            "recommendation":
                "Review repeated fraud-labelled transactions associated with customers."
        },
        {
            "area": "Device Monitoring",
            "recommendation":
                "Collect device identifiers in future datasets to analyze device changes."
        },
        {
            "area": "Account Age",
            "recommendation":
                "Collect account creation dates to analyze new-account payment risks."
        }
    ])

    recommendations.to_csv(
        DATA_DIR / "business_recommendations.csv",
        index=False
    )

    # Visualization 1: Fraud insights
    chart_data = pd.DataFrame({
        "Category": [
            "Overall",
            "High Amount",
            "Night"
        ],
        "Fraud Percentage": [
            fraud_percentage,
            high_amount_fraud_percentage,
            night_fraud_percentage
        ]
    })

    plt.figure(figsize=(9, 5))
    plt.bar(
        chart_data["Category"],
        chart_data["Fraud Percentage"]
    )
    plt.ylabel("Fraud Percentage (%)")
    plt.title("UPI Fraud Business Insights")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "fraud_insights_chart.png")
    plt.close()

    # Visualization 2: Top customers by fraud count
    top_customers = high_risk_customers.head(10)

    if not top_customers.empty:
        plt.figure(figsize=(10, 5))
        plt.bar(
            top_customers["customer_id"].astype(str),
            top_customers["fraud_count"]
        )
        plt.xlabel("Customer ID")
        plt.ylabel("Fraud-labelled Transaction Count")
        plt.title("Top 10 Customers by Fraud-labelled Transactions")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(IMAGE_DIR / "customer_risk_chart.png")
        plt.close()

    print("\n===== PHASE 7 COMPLETED =====")
    print("Reports saved in:", DATA_DIR)
    print("1. business_insights.csv")
    print("2. high_risk_customers.csv")
    print("3. business_recommendations.csv")
    print("Charts saved in:", IMAGE_DIR)


if __name__ == "__main__":
    main()
