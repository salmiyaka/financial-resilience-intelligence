import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Financial Resilience Intelligence",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROCESSED_DIR = os.path.join(
    BASE_DIR, "datasets", "processed"
)

REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# Prefer the latest dataset containing anomaly results
ANOMALY_FILE = os.path.join(
    PROCESSED_DIR, "household_anomalies.csv"
)

FINAL_FILE = os.path.join(
    PROCESSED_DIR, "final_household_dataset.csv"
)

CLUSTER_FILE = os.path.join(
    PROCESSED_DIR, "household_clusters.csv"
)

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    if os.path.exists(ANOMALY_FILE):
        data = pd.read_csv(ANOMALY_FILE)
    elif os.path.exists(FINAL_FILE):
        data = pd.read_csv(FINAL_FILE)
    else:
        return None

    # Add cluster information if not already present
    if (
        "Behaviour_Cluster" not in data.columns
        and os.path.exists(CLUSTER_FILE)
    ):
        cluster_data = pd.read_csv(CLUSTER_FILE)

        if len(cluster_data) == len(data):
            if "Behaviour_Cluster" in cluster_data.columns:
                data["Behaviour_Cluster"] = (
                    cluster_data["Behaviour_Cluster"].values
                )

    return data


df = load_data()

# ==========================================
# APPLICATION TITLE
# ==========================================

st.title("📊 Financial Resilience Intelligence System")

st.markdown(
    """
    **An expenditure-based household analysis platform**

    Explore household consumption patterns, expenditure pressure,
    statistical anomalies and hypothetical financial scenarios
    using HCES 2023–24 data.
    """
)

st.divider()

if df is None:
    st.error(
        "Dataset not found. Please check the datasets/processed folder."
    )
    st.stop()

# ==========================================
# REQUIRED COLUMN CHECK
# ==========================================

required_columns = [
    "MPCE",
    "Sector_Name",
    "Household_Size",
    "Multiplier",
    "Food_Expenditure_Share",
    "Other_Expenditure_Share"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    st.error(f"Required columns missing: {missing}")
    st.stop()

df["Multiplier"] = pd.to_numeric(
    df["Multiplier"], errors="coerce"
)

df["MPCE"] = pd.to_numeric(
    df["MPCE"], errors="coerce"
)

df = df.dropna(
    subset=["MPCE", "Multiplier", "Sector_Name"]
)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Rural vs Urban Analysis",
        "Behavioural Clusters",
        "Expenditure Pressure",
        "Anomaly Detection",
        "Financial Scenario Simulator",
        "Methodology & Limitations"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Data Source: HCES 2023–24, MoSPI, Government of India"
)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def weighted_average(data, value_col):

    valid = data[[value_col, "Multiplier"]].dropna()

    if valid.empty or valid["Multiplier"].sum() == 0:
        return np.nan

    return np.average(
        valid[value_col],
        weights=valid["Multiplier"]
    )


def money(value):
    return f"₹{value:,.2f}"


# ==========================================
# 1. OVERVIEW
# ==========================================

if page == "Overview":

    st.header("Household Expenditure Overview")

    total_households = len(df)

    rural_count = (
        df["Sector_Name"] == "Rural"
    ).sum()

    urban_count = (
        df["Sector_Name"] == "Urban"
    ).sum()

    average_mpce = weighted_average(df, "MPCE")

    weighted_households = df["Multiplier"].sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Sample Households",
        f"{total_households:,}"
    )

    col2.metric(
        "Rural Households",
        f"{rural_count:,}"
    )

    col3.metric(
        "Urban Households",
        f"{urban_count:,}"
    )

    col4.metric(
        "Weighted Average MPCE",
        money(average_mpce)
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        sector_counts = (
            df["Sector_Name"]
            .value_counts()
            .rename_axis("Sector")
            .reset_index(name="Households")
        )

        fig = px.pie(
            sector_counts,
            names="Sector",
            values="Households",
            title="Sample Household Distribution",
            hole=0.45
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        sector_mpce = (
            df.groupby("Sector_Name")
            .apply(
                lambda x: weighted_average(x, "MPCE")
            )
            .reset_index(name="Weighted_MPCE")
        )

        fig = px.bar(
            sector_mpce,
            x="Sector_Name",
            y="Weighted_MPCE",
            title="Weighted MPCE: Rural vs Urban",
            labels={
                "Sector_Name": "Sector",
                "Weighted_MPCE": "MPCE (₹)"
            },
            text_auto=".2f"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Expenditure Composition")

    composition = pd.DataFrame({
        "Category": [
            "Food",
            "Other Consumption",
            "Clothing and Durables"
        ],
        "Average Share": [
            df["Food_Expenditure_Share"].mean(),
            df["Other_Expenditure_Share"].mean(),
            df["Clothing_Durable_Share"].mean()
            if "Clothing_Durable_Share" in df.columns
            else np.nan
        ]
    }).dropna()

    fig = px.bar(
        composition,
        x="Category",
        y="Average Share",
        title="Average Household Expenditure Composition",
        text_auto=".2f"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 2. RURAL VS URBAN ANALYSIS
# ==========================================

elif page == "Rural vs Urban Analysis":

    st.header("Rural vs Urban Expenditure Analysis")

    sector_analysis = (
        df.groupby("Sector_Name")
        .agg(
            Households=("MPCE", "count"),
            Average_MPCE=("MPCE", "mean"),
            Median_MPCE=("MPCE", "median"),
            Average_Household_Size=("Household_Size", "mean"),
            Food_Share=("Food_Expenditure_Share", "mean"),
            Other_Share=("Other_Expenditure_Share", "mean")
        )
        .reset_index()
    )

    st.dataframe(
        sector_analysis.round(2),
        use_container_width=True,
        hide_index=True
    )

    fig = px.box(
        df,
        x="Sector_Name",
        y="MPCE",
        color="Sector_Name",
        title="MPCE Distribution by Sector",
        points=False
    )

    st.plotly_chart(fig, use_container_width=True)

    sector_shares = (
        df.groupby("Sector_Name")[
            [
                "Food_Expenditure_Share",
                "Other_Expenditure_Share"
            ]
        ]
        .mean()
        .reset_index()
        .melt(
            id_vars="Sector_Name",
            var_name="Category",
            value_name="Average Share"
        )
    )

    fig = px.bar(
        sector_shares,
        x="Sector_Name",
        y="Average Share",
        color="Category",
        barmode="group",
        title="Expenditure Composition by Sector"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 3. BEHAVIOURAL CLUSTERS
# ==========================================

elif page == "Behavioural Clusters":

    st.header("Household Behavioural Clustering")

    if "Behaviour_Cluster" not in df.columns:

        st.warning(
            "Behaviour_Cluster column was not found. "
            "Please check household_clusters.csv."
        )

    else:

        cluster_profile = (
            df.groupby("Behaviour_Cluster")
            .agg(
                Households=("MPCE", "count"),
                Average_MPCE=("MPCE", "mean"),
                Median_MPCE=("MPCE", "median"),
                Average_Household_Size=("Household_Size", "mean"),
                Food_Share=("Food_Expenditure_Share", "mean"),
                Other_Share=("Other_Expenditure_Share", "mean")
            )
            .reset_index()
        )

        st.dataframe(
            cluster_profile.round(2),
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                cluster_profile,
                x="Behaviour_Cluster",
                y="Households",
                title="Household Distribution by Cluster",
                text_auto=True
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            fig = px.bar(
                cluster_profile,
                x="Behaviour_Cluster",
                y="Average_MPCE",
                title="Average MPCE by Cluster",
                text_auto=".2f"
            )

            st.plotly_chart(fig, use_container_width=True)

        cluster_composition = cluster_profile.melt(
            id_vars="Behaviour_Cluster",
            value_vars=["Food_Share", "Other_Share"],
            var_name="Category",
            value_name="Average Share"
        )

        fig = px.bar(
            cluster_composition,
            x="Behaviour_Cluster",
            y="Average Share",
            color="Category",
            barmode="group",
            title="Cluster Expenditure Composition"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "Clusters represent statistical consumption patterns. "
            "They are not financial security or vulnerability labels."
        )

# ==========================================
# 4. EXPENDITURE PRESSURE
# ==========================================

elif page == "Expenditure Pressure":

    st.header("Expenditure Pressure Analysis")

    st.write(
        "Households are flagged when their MPCE is in the "
        "bottom 25% and their food expenditure share is in "
        "the top 25% within their sector."
    )

    pressure_results = []

    for sector in df["Sector_Name"].dropna().unique():

        sector_data = df[
            df["Sector_Name"] == sector
        ].copy()

        mpce_threshold = sector_data["MPCE"].quantile(0.25)

        food_threshold = (
            sector_data["Food_Expenditure_Share"].quantile(0.75)
        )

        sector_data["Higher_Pressure"] = (
            (sector_data["MPCE"] <= mpce_threshold)
            & (
                sector_data["Food_Expenditure_Share"]
                >= food_threshold
            )
        )

        weighted_total = sector_data["Multiplier"].sum()

        weighted_pressure = sector_data.loc[
            sector_data["Higher_Pressure"], "Multiplier"
        ].sum()

        pressure_results.append({
            "Sector": sector,
            "MPCE_Bottom_25_Percent": mpce_threshold,
            "Food_Share_Top_25_Percent": food_threshold,
            "Sample_Households": len(sector_data),
            "Higher_Pressure_Households": int(
                sector_data["Higher_Pressure"].sum()
            ),
            "Weighted_Pressure_Estimate": weighted_pressure,
            "Weighted_Pressure_Percentage": (
                weighted_pressure / weighted_total * 100
                if weighted_total else np.nan
            )
        })

    pressure_df = pd.DataFrame(pressure_results)

    st.dataframe(
        pressure_df.round(2),
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        pressure_df,
        x="Sector",
        y="Weighted_Pressure_Percentage",
        title="Weighted Higher Expenditure Pressure (%)",
        text_auto=".2f"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "This is a relative expenditure pressure indicator, "
        "not an official poverty line or a confirmed measure "
        "of financial vulnerability."
    )

# ==========================================
# 5. ANOMALY DETECTION
# ==========================================

elif page == "Anomaly Detection":

    st.header("Isolation Forest Anomaly Detection")

    if "Anomaly_Status" not in df.columns:

        st.warning(
            "Anomaly results were not found. "
            "Please check household_anomalies.csv."
        )

    else:

        anomaly_summary = (
            df.groupby(["Sector_Name", "Anomaly_Status"])
            .agg(
                Households=("MPCE", "count"),
                Average_MPCE=("MPCE", "mean"),
                Average_Food_Share=(
                    "Food_Expenditure_Share", "mean"
                )
            )
            .reset_index()
        )

        st.dataframe(
            anomaly_summary.round(2),
            use_container_width=True,
            hide_index=True
        )

        fig = px.histogram(
            df,
            x="MPCE",
            color="Anomaly_Status",
            facet_col="Sector_Name",
            title="MPCE Distribution: Typical vs Anomalous Households",
            nbins=50
        )

        st.plotly_chart(fig, use_container_width=True)

        anomaly_counts = (
            df.groupby(["Sector_Name", "Anomaly_Status"])
            .size()
            .reset_index(name="Households")
        )

        fig = px.bar(
            anomaly_counts,
            x="Sector_Name",
            y="Households",
            color="Anomaly_Status",
            barmode="group",
            title="Anomaly Distribution by Sector"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "Anomalies are unusual statistical patterns, "
            "not confirmed cases of financial distress."
        )

# ==========================================
# 6. FINANCIAL SCENARIO SIMULATOR
# ==========================================

elif page == "Financial Scenario Simulator":

    st.header("What-If Financial Scenario Simulator")

    st.write(
        "Enter hypothetical household income and savings "
        "to explore how changes in income and expenses "
        "may affect a monthly budget."
    )

    st.info(
        "HCES does not provide complete household income "
        "or savings. These values must be entered by the user."
    )

    col1, col2 = st.columns(2)

    with col1:

        sector_choice = st.selectbox(
            "Select household sector",
            ["Rural", "Urban"]
        )

        sector_data = df[
            df["Sector_Name"] == sector_choice
        ]

        reference_mpce = sector_data["MPCE"].median()

        household_size = st.number_input(
            "Household size",
            min_value=1,
            max_value=30,
            value=4
        )

        monthly_income = st.number_input(
            "Hypothetical monthly household income (₹)",
            min_value=0.0,
            value=30000.0,
            step=1000.0
        )

        current_savings = st.number_input(
            "Hypothetical current savings (₹)",
            min_value=0.0,
            value=50000.0,
            step=1000.0
        )

    with col2:

        income_reduction = st.slider(
            "Income reduction (%)",
            min_value=0,
            max_value=100,
            value=10
        )

        expense_increase = st.slider(
            "Expense increase (%)",
            min_value=0,
            max_value=100,
            value=10
        )

        unexpected_expense = st.number_input(
            "Unexpected expense (₹)",
            min_value=0.0,
            value=5000.0,
            step=500.0
        )

    baseline_expenses = reference_mpce * household_size

    st.metric(
        "Estimated Monthly Expenditure Baseline",
        money(baseline_expenses),
        help=(
            "Calculated using the selected sector's median "
            "sample MPCE multiplied by the entered household size."
        )
    )

    if st.button(
        "Run Financial Simulation",
        type="primary",
        use_container_width=True
    ):

        adjusted_income = monthly_income * (
            1 - income_reduction / 100
        )

        adjusted_expenses = baseline_expenses * (
            1 + expense_increase / 100
        )

        total_expenses = (
            adjusted_expenses + unexpected_expense
        )

        monthly_balance = adjusted_income - total_expenses

        projected_savings = current_savings + monthly_balance

        result_col1, result_col2, result_col3 = st.columns(3)

        result_col1.metric(
            "Adjusted Monthly Income",
            money(adjusted_income)
        )

        result_col2.metric(
            "Total Scenario Expenses",
            money(total_expenses)
        )

        result_col3.metric(
            "Remaining Monthly Balance",
            money(monthly_balance)
        )

        st.subheader("Simulation Outcome")

        st.metric(
            "Projected Savings After One Month",
            money(projected_savings)
        )

        if monthly_balance > 0:
            st.success("The scenario produces a monthly surplus.")

        elif monthly_balance == 0:
            st.info("The scenario reaches the break-even point.")

        else:
            st.error("The scenario produces a monthly deficit.")

        comparison = pd.DataFrame({
            "Category": [
                "Adjusted Income",
                "Total Expenses"
            ],
            "Amount": [
                adjusted_income,
                total_expenses
            ]
        })

        fig = px.bar(
            comparison,
            x="Category",
            y="Amount",
            title="Scenario Income vs Expenses",
            text_auto=",.2f"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Projected savings assume the monthly balance is "
            "added to or deducted from the entered savings. "
            "This is a hypothetical scenario, not a forecast."
        )

# ==========================================
# 7. METHODOLOGY AND LIMITATIONS
# ==========================================

elif page == "Methodology & Limitations":

    st.header("Methodology and Limitations")

    st.subheader("Dataset")

    st.write(
        """
        This project uses the Household Consumption Expenditure
        Survey (HCES) 2023–24 published by the Ministry of
        Statistics and Programme Implementation (MoSPI), India.
        """
    )

    st.subheader("Analytical Methods")

    st.markdown(
        """
        - Household expenditure calculation and MPCE analysis.
        - Rural and urban expenditure comparisons.
        - MiniBatchKMeans clustering for consumption profiles.
        - Relative expenditure pressure indicators.
        - Isolation Forest for statistical anomaly detection.
        - Hypothetical what-if financial scenario simulation.
        """
    )

    st.subheader("Important Data Limitations")

    st.markdown(
        """
        1. HCES primarily measures household consumption expenditure.
        2. It does not provide complete income, savings, debt or bank balance information.
        3. Expenditure pressure indicators are relative sample-based measures.
        4. Clusters describe consumption patterns, not financial security.
        5. Anomalies are statistical observations, not verified financial distress.
        6. Scenario simulations use hypothetical user-entered income and savings.
        7. Survey estimates should be interpreted with the survey design and weights in mind.
        """
    )

    st.subheader("Data Source")

    st.markdown(
        "[MoSPI National Data Archive - HCES 2023–24](https://microdata.gov.in/NADA/index.php/catalog/237)"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Financial Resilience Intelligence System | "
    "HCES 2023–24 | Academic Data Science Project"
)


# ==========================================
# DOWNLOADABLE REPORTS
# ==========================================

st.sidebar.divider()
st.sidebar.subheader("Download Reports")

# Household dataset
household_csv = df.to_csv(index=False).encode("utf-8")

st.sidebar.download_button(
    label="Download Household Data",
    data=household_csv,
    file_name="financial_household_analysis.csv",
    mime="text/csv"
)

# Anomaly summary
if "Anomaly_Status" in df.columns:

    anomaly_report = (
        df.groupby(["Sector_Name", "Anomaly_Status"])
        .agg(
            Households=("MPCE", "count"),
            Average_MPCE=("MPCE", "mean"),
            Average_Food_Share=(
                "Food_Expenditure_Share", "mean"
            )
        )
        .reset_index()
    )

    st.sidebar.download_button(
        label="Download Anomaly Summary",
        data=anomaly_report.to_csv(index=False).encode("utf-8"),
        file_name="anomaly_summary.csv",
        mime="text/csv"
    )

# Scenario comparison
scenario_file = os.path.join(
    REPORTS_DIR, "scenario_comparison.csv"
)

if os.path.exists(scenario_file):

    with open(scenario_file, "rb") as file:
        st.sidebar.download_button(
            label="Download Scenario Comparison",
            data=file,
            file_name="scenario_comparison.csv",
            mime="text/csv"
        )