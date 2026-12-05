
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="UPI Fraud Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= DARK THEME =================
st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: white;
}
header {visibility: hidden;}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3, p, label {
    color: #f1f5f9 !important;
}

[data-testid="stSidebar"] {
    background: #101a30;
    border-right: 1px solid #263653;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg,#172746,#293f68);
    border: 1px solid #45618b;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0 5px 18px rgba(0,0,0,.25);
}

[data-testid="stMetricLabel"] {
    color: #bfdbfe !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
    font-size: 30px;
    font-weight: bold;
}

.hero {
    background: linear-gradient(110deg,#173b70,#49318b);
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 25px;
    border: 1px solid #506da5;
}

.hero h1 {
    font-size: 34px;
}

.hero p {
    color: #dbeafe !important;
    font-size: 16px;
}

.section-title {
    color: #7dd3fc;
    font-size: 23px;
    font-weight: bold;
    margin-top: 20px;
    margin-bottom: 15px;
}

div.stButton > button,
div.stDownloadButton > button {
    background: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
}

[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ================= CHART THEME =================
chart_layout = dict(
    template="plotly_dark",
    paper_bgcolor="#111b32",
    plot_bgcolor="#111b32",
    font=dict(color="white", family="Arial"),
    margin=dict(l=25, r=25, t=45, b=35),
    hoverlabel=dict(
        bgcolor="#1e293b",
        font_color="white"
    )
)


# ================= LOAD DATA =================
@st.cache_data
def load_data():
    data = pd.read_csv("data/upi_transactions.csv")

    data["is_fraud"] = pd.to_numeric(
        data["is_fraud"],
        errors="coerce"
    ).fillna(0).astype(int)

    return data


df = load_data()


# ================= SIDEBAR =================
st.sidebar.markdown("# 💳 UPI ANALYTICS")
st.sidebar.caption("Fraud Detection & Monitoring System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "📊 Fraud Analysis",
        "🚨 Fraud Alerts",
        "📁 Transaction Data",
        "🧠 Anomaly Detection",
        "⚖️ Fraud Risk Scoring",
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔎 FILTERS")

filtered_df = df.copy()

if "merchant_category" in df.columns:

    categories = ["All"] + sorted(
        df["merchant_category"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_category = st.sidebar.selectbox(
        "Merchant Category",
        categories,
        index=0
    )

    if selected_category != "All":
        filtered_df = filtered_df[
            filtered_df["merchant_category"].astype(str)
            == selected_category
        ]

if "transaction_hour" in df.columns and not df.empty:

    min_hour = int(df["transaction_hour"].min())
    max_hour = int(df["transaction_hour"].max())

    if min_hour < max_hour:

        selected_hours = st.sidebar.slider(
            "Transaction Hour",
            min_hour,
            max_hour,
            (min_hour, max_hour)
        )

        filtered_df = filtered_df[
            filtered_df["transaction_hour"].between(
                selected_hours[0],
                selected_hours[1]
            )
        ]

st.sidebar.markdown("---")
st.sidebar.success("● SYSTEM ACTIVE")
st.sidebar.caption("UPI Fraud Statistical Signals")


# ================= METRICS =================
total = len(filtered_df)

fraud = int(filtered_df["is_fraud"].sum())

genuine = total - fraud

fraud_rate = (
    fraud / total * 100 if total > 0 else 0
)


# ================= HEADER =================
st.markdown("""
<div class="hero">
    <h1>💳 UPI Fraud Statistical Signals</h1>
    <p>Advanced Transaction Monitoring & Fraud Analytics Dashboard</p>
    <p>📊 Statistical Insights | 🔐 Fraud Detection | 🚨 Risk Monitoring</p>
</div>
""", unsafe_allow_html=True)


# ================= REUSABLE CHARTS =================

def fraud_distribution(data):

    counts = data["is_fraud"].value_counts().reindex(
        [0, 1], fill_value=0
    )

    fig = px.pie(
        names=["Genuine", "Fraud"],
        values=counts.values,
        hole=0.65,
        color=["Genuine", "Fraud"],
        color_discrete_map={
            "Genuine": "#38bdf8",
            "Fraud": "#fb7185"
        }
    )

    fig.update_traces(
        textinfo="label+percent",
        marker=dict(line=dict(color="#111b32", width=3))
    )

    fig.update_layout(
        **chart_layout,
        showlegend=True,
        annotations=[dict(
            text=f"{len(data):,}<br>Transactions",
            x=0.5,
            y=0.5,
            font_size=18,
            showarrow=False
        )]
    )

    return fig


def merchant_chart(data):

    merchant = (
        data.groupby("merchant_category")["is_fraud"]
        .mean().mul(100)
        .sort_values(ascending=False)
        .reset_index()
    )

    merchant.columns = [
        "Merchant Category",
        "Fraud Rate (%)"
    ]

    fig = px.bar(
        merchant,
        x="Merchant Category",
        y="Fraud Rate (%)",
        color="Fraud Rate (%)",
        color_continuous_scale="Purples",
        text_auto=".2f"
    )

    fig.update_layout(**chart_layout)

    return fig


def hourly_chart(data):

    hourly = (
        data.groupby("transaction_hour")["is_fraud"]
        .mean().mul(100)
        .reset_index()
    )

    fig = px.line(
        hourly,
        x="transaction_hour",
        y="is_fraud",
        markers=True,
        labels={
            "transaction_hour": "Hour of Day",
            "is_fraud": "Fraud Rate (%)"
        }
    )

    fig.update_traces(
        line=dict(color="#22d3ee", width=3),
        marker=dict(size=8, color="#a78bfa")
    )

    fig.update_layout(**chart_layout)

    return fig


def amount_chart(data):

    amount = (
        data.groupby("is_fraud")["transaction_amount"]
        .mean()
        .reset_index()
    )

    amount["Transaction Type"] = amount["is_fraud"].map({
        0: "Genuine",
        1: "Fraud"
    })

    fig = px.bar(
        amount,
        x="Transaction Type",
        y="transaction_amount",
        color="Transaction Type",
        color_discrete_map={
            "Genuine": "#a78bfa",
            "Fraud": "#fb7185"
        },
        text_auto=".2f",
        labels={
            "transaction_amount": "Average Transaction Amount"
        }
    )

    fig.update_layout(
        **chart_layout,
        showlegend=False
    )

    return fig


# ================= DASHBOARD PAGE =================
if page == "🏠 Dashboard":

    st.markdown(
        '<div class="section-title">📌 OVERVIEW</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Transactions", f"{fraud:,}")
    c3.metric("Genuine Transactions", f"{genuine:,}")
    c4.metric("Fraud Rate", f"{fraud_rate:.2f}%")

    st.markdown("---")
    st.markdown("## 📊 FRAUD ANALYTICS")

    left, right = st.columns(2)

    with left:
        st.markdown("### Fraud Distribution")

        if total > 0:
            st.plotly_chart(
                fraud_distribution(filtered_df),
                use_container_width=True
            )
        else:
            st.info("No transactions available.")

    with right:
        st.markdown("### Merchant Category Analysis")

        if "merchant_category" in filtered_df.columns:
            if total > 0:
                st.plotly_chart(
                    merchant_chart(filtered_df),
                    use_container_width=True
                )
            else:
                st.info("No transactions available.")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.markdown("### ⏰ Hourly Fraud Analysis")

        if "transaction_hour" in filtered_df.columns:
            if total > 0:
                st.plotly_chart(
                    hourly_chart(filtered_df),
                    use_container_width=True
                )
            else:
                st.info("No transactions available.")

    with right:
        st.markdown("### 💰 Transaction Amount Analysis")

        if "transaction_amount" in filtered_df.columns:
            if total > 0:
                st.plotly_chart(
                    amount_chart(filtered_df),
                    use_container_width=True
                )
            else:
                st.info("No transactions available.")

    st.markdown("---")

    st.success("Dashboard Loaded Successfully!")


# ================= FRAUD ANALYSIS PAGE =================
elif page == "📊 Fraud Analysis":

    st.markdown("## 📊 DETAILED FRAUD ANALYSIS")

    a, b = st.columns(2)

    a.metric("Fraud Transactions", f"{fraud:,}")
    b.metric("Fraud Rate", f"{fraud_rate:.2f}%")

    if total > 0:

        if "merchant_category" in filtered_df.columns:
            st.markdown("### 🏪 Merchant Fraud Analysis")

            st.plotly_chart(
                merchant_chart(filtered_df),
                use_container_width=True
            )

        if "transaction_hour" in filtered_df.columns:
            st.markdown("### ⏰ Hourly Fraud Analysis")

            st.plotly_chart(
                hourly_chart(filtered_df),
                use_container_width=True
            )

        if "transaction_amount" in filtered_df.columns:
            st.markdown("### 💰 Amount Analysis")

            st.plotly_chart(
                amount_chart(filtered_df),
                use_container_width=True
            )

    else:
        st.info("No transactions available for analysis.")


# ================= FRAUD ALERTS PAGE =================
elif page == "🚨 Fraud Alerts":

    st.markdown("## 🚨 FRAUD MONITORING CENTER")

    fraud_data = filtered_df[
        filtered_df["is_fraud"] == 1
    ]

    a, b = st.columns(2)

    a.metric("Detected Fraud Cases", f"{len(fraud_data):,}")
    b.metric("Fraud Rate", f"{fraud_rate:.2f}%")

    st.markdown("---")
    st.markdown("### ⚠️ Suspicious Transactions")

    if not fraud_data.empty:

        st.warning(
            f"{len(fraud_data):,} transactions are marked as fraud in the selected data."
        )

        st.dataframe(
            fraud_data.head(100),
            use_container_width=True,
            hide_index=True
        )

        csv = fraud_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Fraud Records",
            csv,
            "upi_fraud_records.csv",
            "text/csv"
        )

    else:
        st.success("No fraud transactions found in the selected data.")


# ================= ANOMALY DETECTION PAGE =================
elif page == "🧠 Anomaly Detection":

    st.markdown("## 🧠 STATISTICAL ANOMALY DETECTION")

    st.caption(
        "Uses the Interquartile Range (IQR) method "
        "to identify unusual transaction amounts."
    )

    if "transaction_amount" not in filtered_df.columns:
        st.error("Transaction amount column not found.")

    else:
        anomaly_df = filtered_df.copy()

        anomaly_df["transaction_amount"] = pd.to_numeric(
            anomaly_df["transaction_amount"],
            errors="coerce"
        )

        anomaly_df = anomaly_df.dropna(
            subset=["transaction_amount"]
        )

        if anomaly_df.empty:
            st.info("No valid transaction amounts found.")

        else:
            q1 = anomaly_df["transaction_amount"].quantile(0.25)
            q3 = anomaly_df["transaction_amount"].quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            anomaly_df["anomaly_status"] = "Normal"

            anomaly_mask = (
                (anomaly_df["transaction_amount"] < lower_bound)
                |
                (anomaly_df["transaction_amount"] > upper_bound)
            )

            anomaly_df.loc[
                anomaly_mask, "anomaly_status"
            ] = "Amount Anomaly"

            anomaly_data = anomaly_df[anomaly_mask].copy()

            checked_count = len(anomaly_df)
            anomaly_count = len(anomaly_data)

            anomaly_rate = (
                anomaly_count / checked_count * 100
                if checked_count else 0
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("Transactions Checked", checked_count)
            c2.metric("Amount Anomalies", anomaly_count)
            c3.metric("Anomaly Rate", f"{anomaly_rate:.2f}%")

            st.markdown("---")
            st.markdown("### 📏 IQR Detection Limits")

            c1, c2 = st.columns(2)

            c1.metric("Lower Bound", f"{lower_bound:,.2f}")
            c2.metric("Upper Bound", f"{upper_bound:,.2f}")

            st.markdown("### ⚠️ Unusual Transaction Amounts")

            if not anomaly_data.empty:

                st.dataframe(
                    anomaly_data,
                    use_container_width=True,
                    hide_index=True
                )

                csv = anomaly_data.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "⬇️ Download Amount Anomaly Report",
                    csv,
                    "upi_amount_anomaly_report.csv",
                    "text/csv"
                )

            else:
                st.success("No unusual transaction amounts found.")

            st.markdown("---")
            st.markdown("### 📊 Transaction Amount Distribution")

            chart_data = anomaly_df.copy()

            fig = px.histogram(
                chart_data,
                x="transaction_amount",
                color="anomaly_status",
                nbins=40
            )

            fig.update_layout(**chart_layout)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.warning(
                "Statistical amount anomalies are not automatically "
                "confirmed fraud transactions."
            )

# ================= FRAUD RISK SCORING PAGE =================
elif page == "⚖️ Fraud Risk Scoring":

    st.markdown("## ⚖️ ADVANCED FRAUD RISK SCORING")

    st.caption(
        "Rule-based risk assessment using transaction and account indicators."
    )

    risk_df = filtered_df.copy()

    # Initialize risk score
    risk_df["risk_score"] = 0

    # Convert transaction amount
    amount = pd.to_numeric(
        risk_df["transaction_amount"],
        errors="coerce"
    ).fillna(0)

    # Rule 1: Unusually high transaction amount
    q1 = amount.quantile(0.25)
    q3 = amount.quantile(0.75)
    iqr = q3 - q1
    upper_limit = q3 + (1.5 * iqr)

    risk_df.loc[amount > upper_limit, "risk_score"] += 25

    # Rule 2: Transaction amount exceeds account balance
    if "account_balance" in risk_df.columns:

        balance = pd.to_numeric(
            risk_df["account_balance"],
            errors="coerce"
        )

        mask = (
            balance.notna()
            & (balance > 0)
            & (amount > balance)
        )

        risk_df.loc[mask, "risk_score"] += 25

    # Rule 3: Low credit score
    if "credit_score" in risk_df.columns:

        credit = pd.to_numeric(
            risk_df["credit_score"],
            errors="coerce"
        )

        risk_df.loc[
            credit.notna() & (credit < 600),
            "risk_score"
        ] += 15

    # Rule 4: KYC verification
    if "kyc_status" in risk_df.columns:

        kyc = risk_df["kyc_status"].astype(str).str.lower().str.strip()

        verified = kyc.str.contains(
            r"verif|complete|approved|yes|true|^1$",
            regex=True,
            na=False
        )

        risk_df.loc[~verified, "risk_score"] += 20

    # Rule 5: Suspicious transaction status
    if "transaction_status" in risk_df.columns:

        status = (
            risk_df["transaction_status"]
            .astype(str)
            .str.lower()
            .str.strip()
        )

        suspicious = status.isin([
            "failed",
            "declined",
            "reversed",
            "pending",
            "blocked"
        ])

        risk_df.loc[suspicious, "risk_score"] += 10

    # Keep score between 0 and 100
    risk_df["risk_score"] = risk_df["risk_score"].clip(0, 100)

    # Risk classification
    risk_df["risk_level"] = "Low Risk"

    risk_df.loc[
        risk_df["risk_score"].between(31, 70),
        "risk_level"
    ] = "Medium Risk"

    risk_df.loc[
        risk_df["risk_score"] > 70,
        "risk_level"
    ] = "High Risk"

    # Metrics
    high = (risk_df["risk_level"] == "High Risk").sum()
    medium = (risk_df["risk_level"] == "Medium Risk").sum()
    low = (risk_df["risk_level"] == "Low Risk").sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Transactions", f"{len(risk_df):,}")
    c2.metric("High Risk", f"{high:,}")
    c3.metric("Medium Risk", f"{medium:,}")
    c4.metric("Low Risk", f"{low:,}")

    st.markdown("---")

    # Risk distribution
    st.markdown("### 📊 Risk Distribution")

    risk_counts = risk_df["risk_level"].value_counts().reindex(
        ["Low Risk", "Medium Risk", "High Risk"],
        fill_value=0
    ).reset_index()

    risk_counts.columns = ["Risk Level", "Transactions"]

    fig = px.pie(
        risk_counts,
        names="Risk Level",
        values="Transactions",
        hole=0.55,
        color="Risk Level",
        color_discrete_map={
            "Low Risk": "#22c55e",
            "Medium Risk": "#facc15",
            "High Risk": "#ef4444"
        }
    )

    fig.update_layout(**chart_layout)

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # High-risk transactions
    st.markdown("### 🚨 High-Risk Transactions")

    high_risk_df = risk_df[
        risk_df["risk_level"] == "High Risk"
    ].sort_values("risk_score", ascending=False)

    if not high_risk_df.empty:

        st.dataframe(
            high_risk_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.success("No high-risk transactions found.")

    # Download report
    st.markdown("---")

    csv = risk_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Fraud Risk Report",
        csv,
        "upi_fraud_risk_report.csv",
        "text/csv"
    )

    st.info(
        "Risk scores are rule-based indicators, not confirmed fraud predictions."
    )

# ================= TRANSACTION DATA PAGE =================
elif page == "📁 Transaction Data":

    st.markdown("## 📁 TRANSACTION RECORDS")

    st.metric("Available Records", f"{total:,}")

    search = st.text_input(
        "🔍 Search transaction records"
    )

    display_df = filtered_df.copy()

    if search:

        mask = display_df.astype(str).apply(
            lambda col: col.str.contains(
                search,
                case=False,
                na=False
            )
        ).any(axis=1)

        display_df = display_df[mask]

    st.caption(f"Showing {len(display_df):,} records")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    csv = display_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Transaction Data",
        csv,
        "upi_transaction_data.csv",
        "text/csv"
    )


# ================= FOOTER =================
st.markdown("---")

st.markdown("""
<center style="color:#94a3b8;">
💳 UPI Fraud Statistical Signals<br>
Powered by Python | Streamlit | Plotly
</center>
""", unsafe_allow_html=True)
