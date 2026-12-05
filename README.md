# UPI Fraud Statistical Signal Analysis

## Project Overview

UPI Fraud Statistical Signal Analysis is a Python-based data analysis project that studies UPI transaction behaviour and identifies statistical patterns and signals associated with fraudulent transactions.

The project uses descriptive statistics, outlier detection, pattern analysis, hypothesis testing, and business insights to understand suspicious transaction behaviour.

## Dataset Details

- Total Transactions: 153,986
- Fraud Transactions: 1,211
- Legitimate Transactions: 152,775
- Fraud Percentage: 0.786%
- Total Unique Customers: 68,391
- Customers with Fraud-Labelled Transactions: 1,199

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit

## Project Phases

### Phase 1: Data Understanding
- Dataset loading
- Data exploration
- Understanding transaction attributes
- Fraud distribution analysis

### Phase 2: Descriptive Statistical Analysis
- Mean
- Median
- Standard Deviation
- Quartiles
- Percentiles
- Skewness
- Transaction frequency analysis

### Phase 3: Outlier Detection
- Interquartile Range (IQR)
- Identification of unusual transactions
- Outlier transaction analysis

### Phase 4: Pattern Analysis
- Transaction amount patterns
- Transaction frequency patterns
- Payment channel analysis
- Merchant category analysis
- Time-based fraud patterns

### Phase 5: Hypothesis Testing
- Null hypothesis and alternative hypothesis
- Chi-square test
- P-value analysis
- Statistical decision making

### Phase 6: Statistical Fraud Signals
- Identification of suspicious statistical signals
- Fraud signal comparison
- High-value transaction analysis

### Phase 7: Business Insights
- Overall fraud insights
- Transaction behaviour analysis
- Customer-level fraud-labelled transaction analysis
- Business recommendations

## Key Findings

- 153,986 total transactions were analysed.
- 1,211 transactions were labelled as fraudulent.
- Overall fraud percentage was 0.786%.
- 14,082 transactions were identified as outliers.
- 99 fraud-labelled transactions were found among outliers.
- 7,700 high-amount transactions were identified.
- 59 fraud-labelled transactions were found among high-amount transactions.
- 1,199 customers had fraud-labelled transactions.

## Project Structure

```text
UPI_Fraud_Statistical_Signals/
│
├── data/
│   ├── CSV datasets
│   └── Analysis reports
│
├── images/
│   ├── fraud_insights_chart.png
│   ├── customer_risk_chart.png
│   ├── fraud_correlation_heatmap.png
│   └── Other analysis charts
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── src/
│   ├── Python analysis scripts
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Visualizations

The project generates charts to understand fraud patterns and statistical signals.

Important visualizations include:

- Fraud Insights Chart
- Customer Risk Chart
- Fraud Correlation Heatmap
- Fraud Signal Comparison
- Amount vs Fraud
- Channel vs Fraud
- Merchant Category vs Fraud
- Time vs Fraud

## Generated Reports

- business_insights.csv
- high_risk_customers.csv
- business_recommendations.csv
- fraud_signal_report.csv
- hypothesis_testing_results.csv
- upi_outlier_analysis.csv

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project directory:

```bash
cd UPI_Fraud_Statistical_Signals
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the environment:

```bash
venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the analysis scripts from the src folder in the appropriate project workflow order.

## Conclusion

This project demonstrates how statistical analysis can be used to understand UPI transaction behaviour and identify patterns associated with fraudulent transactions.

It provides useful insights through statistical methods, visualizations, and business recommendations.

## Important Note

Customers listed in the customer risk report are identified based on fraud-labelled transactions in the dataset. This report is not an independently validated customer-level fraud prediction.

Statistical signals and outlier detection indicate unusual patterns and should not be treated as confirmed fraud.

## Author

UPI Fraud Statistical Signal Analysis Project