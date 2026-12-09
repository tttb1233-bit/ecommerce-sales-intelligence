
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
import warnings
from io import BytesIO

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. WEBSITE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="E-Commerce Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. CUSTOM WEBSITE DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #171b29;
}

h1, h2, h3 {
    color: #ffffff;
}

.metric-card {
    background-color: #1c2233;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #343b50;
}

.metric-label {
    color: #aab2c8;
    font-size: 14px;
}

.metric-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. HEADER
# --------------------------------------------------

st.title("🛒 E-Commerce Sales Intelligence")
st.markdown(
    "### Business Analytics | Customer Insights | Machine Learning"
)

st.markdown(
    "Analyze sales, discover customer behaviour, "
    "identify business opportunities and forecast revenue."
)

st.divider()

# --------------------------------------------------
# 4. DATASET LOADING
# --------------------------------------------------

DATA_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/00352/Online%20Retail.xlsx"
)

@st.cache_data
def load_default_dataset():

    response = requests.get(
        DATA_URL,
        timeout=120
    )

    response.raise_for_status()

    return pd.read_excel(
        BytesIO(response.content)
    )


@st.cache_data
def clean_dataset(raw):

    df = raw.copy()

    required_columns = [
        "InvoiceNo",
        "StockCode",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "Country"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.drop_duplicates()

    df = df.dropna(
        subset=required_columns
    )

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)

    df = df[
        ~df["InvoiceNo"].str.upper().str.startswith("C")
    ]

    df["Quantity"] = pd.to_numeric(
        df["Quantity"],
        errors="coerce"
    )

    df["UnitPrice"] = pd.to_numeric(
        df["UnitPrice"],
        errors="coerce"
    )

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce",
        dayfirst=True
    )

    df = df.dropna(
        subset=[
            "Quantity",
            "UnitPrice",
            "InvoiceDate"
        ]
    )

    df = df[
        (df["Quantity"] > 0) &
        (df["UnitPrice"] > 0)
    ].copy()

    df["Revenue"] = (
        df["Quantity"] * df["UnitPrice"]
    )

    df["Year"] = df["InvoiceDate"].dt.year

    df["Month"] = df["InvoiceDate"].dt.month

    df["Year_Month"] = (
        df["InvoiceDate"].dt.to_period("M").astype(str)
    )

    return df


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

st.sidebar.title("📊 Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Home Dashboard",
        "Sales Analytics",
        "Product Analytics",
        "Customer Analytics",
        "RFM & Segmentation",
        "Sales Forecasting",
        "Regional Analytics",
        "Download Reports"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("📁 Upload Sales Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel dataset",
    type=["csv", "xlsx"]
)

st.sidebar.caption(
    "Use the UCI Online Retail dataset or your own "
    "compatible transaction dataset."
)

# --------------------------------------------------
# 6. LOAD AND PROCESS DATA
# --------------------------------------------------

@st.cache_data
def read_uploaded_file(file_bytes, filename):

    if filename.lower().endswith(".csv"):

        return pd.read_csv(
            BytesIO(file_bytes)
        )

    return pd.read_excel(
        BytesIO(file_bytes)
    )


try:

    if uploaded_file is not None:

        raw_data = read_uploaded_file(
            uploaded_file.getvalue(),
            uploaded_file.name
        )

        dataset_name = uploaded_file.name

    else:

        raw_data = load_default_dataset()

        dataset_name = "UCI Online Retail Dataset"

    data = clean_dataset(raw_data)

except Exception as error:

    st.error(
        f"Unable to load the dataset: {error}"
    )

    st.info(
        "Upload a valid CSV or Excel file containing "
        "the required sales columns."
    )

    st.stop()


# Customer dataset
if "CustomerID" in data.columns:

    customer_data = data.dropna(
        subset=["CustomerID"]
    ).copy()

    customer_data["CustomerID"] = (
        customer_data["CustomerID"].astype(str)
    )

else:

    customer_data = pd.DataFrame()


# --------------------------------------------------
# 7. GLOBAL BUSINESS KPIs
# --------------------------------------------------

total_revenue = data["Revenue"].sum()

total_orders = data["InvoiceNo"].nunique()

total_products = data["StockCode"].nunique()

total_customers = (
    customer_data["CustomerID"].nunique()
    if not customer_data.empty else 0
)

average_order_value = (
    total_revenue / total_orders
    if total_orders else 0
)

# --------------------------------------------------
# 8. HOME DASHBOARD
# --------------------------------------------------

if page == "Home Dashboard":

    st.header("📈 Business Overview")

    st.caption(f"Dataset: {dataset_name}")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Revenue",
            f"£{total_revenue:,.2f}"
        )

    with col2:

        st.metric(
            "Total Orders",
            f"{total_orders:,}"
        )

    with col3:

        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

    with col4:

        st.metric(
            "Average Order Value",
            f"£{average_order_value:,.2f}"
        )

    st.divider()

    left, right = st.columns(2)

    monthly = (
        data.set_index("InvoiceDate")
        ["Revenue"]
        .resample("MS")
        .sum()
        .reset_index()
    )

    with left:

        fig = px.line(
            monthly,
            x="InvoiceDate",
            y="Revenue",
            markers=True,
            title="Monthly Revenue Trend"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        top_countries = (
            data.groupby("Country")["Revenue"]
            .sum()
            .nlargest(10)
            .reset_index()
        )

        fig = px.bar(
            top_countries,
            x="Revenue",
            y="Country",
            orientation="h",
            title="Top 10 Countries"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Recent Transactions")

    st.dataframe(
        data.sort_values(
            "InvoiceDate",
            ascending=False
        ).head(20),
        use_container_width=True
    )


# --------------------------------------------------
# 9. SALES ANALYTICS
# --------------------------------------------------

elif page == "Sales Analytics":

    st.header("💰 Sales Performance Analysis")

    monthly = (
        data.groupby("Year_Month")
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("InvoiceNo", "nunique")
        )
        .reset_index()
    )

    monthly["Year_Month"] = pd.to_datetime(
        monthly["Year_Month"]
    )

    fig = px.line(
        monthly,
        x="Year_Month",
        y="Revenue",
        markers=True,
        title="Monthly Revenue"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    fig = px.bar(
        monthly,
        x="Year_Month",
        y="Orders",
        title="Monthly Orders"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    yearly = (
        data.groupby("Year")["Revenue"]
        .sum()
        .reset_index()
    )

    st.subheader("Yearly Revenue")

    st.dataframe(
        yearly,
        use_container_width=True
    )


# --------------------------------------------------
# 10. PRODUCT ANALYTICS
# --------------------------------------------------

elif page == "Product Analytics":

    st.header("📦 Product Performance")

    if "Description" not in data.columns:

        st.warning(
            "The uploaded dataset does not contain Description."
        )

        st.stop()

    product_analysis = (
        data.groupby("Description")
        .agg(
            Units_Sold=("Quantity", "sum"),
            Revenue=("Revenue", "sum")
        )
        .reset_index()
    )

    col1, col2 = st.columns(2)

    with col1:

        top_units = product_analysis.nlargest(
            10,
            "Units_Sold"
        )

        fig = px.bar(
            top_units,
            x="Units_Sold",
            y="Description",
            orientation="h",
            title="Top 10 Best-Selling Products"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        top_revenue = product_analysis.nlargest(
            10,
            "Revenue"
        )

        fig = px.bar(
            top_revenue,
            x="Revenue",
            y="Description",
            orientation="h",
            title="Top 10 Products by Revenue"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Complete Product Report")

    st.dataframe(
        product_analysis.sort_values(
            "Revenue",
            ascending=False
        ),
        use_container_width=True
    )


# --------------------------------------------------
# 11. CUSTOMER ANALYTICS
# --------------------------------------------------

elif page == "Customer Analytics":

    st.header("👥 Customer Purchasing Behaviour")

    if customer_data.empty:

        st.warning(
            "CustomerID is required for customer analytics."
        )

        st.stop()

    customer_summary = (
        customer_data.groupby("CustomerID")
        .agg(
            Orders=("InvoiceNo", "nunique"),
            Spending=("Revenue", "sum"),
            Units=("Quantity", "sum")
        )
        .reset_index()
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            customer_summary,
            x="Spending",
            nbins=40,
            title="Customer Spending Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.scatter(
            customer_summary,
            x="Orders",
            y="Spending",
            title="Customer Orders vs Spending"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Top 20 Customers")

    st.dataframe(
        customer_summary.nlargest(
            20,
            "Spending"
        ),
        use_container_width=True
    )


# --------------------------------------------------
# 12. RFM AND CUSTOMER SEGMENTATION
# --------------------------------------------------

elif page == "RFM & Segmentation":

    st.header("🎯 Customer Segmentation")

    if customer_data.empty:

        st.warning(
            "CustomerID is required for RFM analysis."
        )

        st.stop()

    reference_date = (
        customer_data["InvoiceDate"].max()
        + pd.Timedelta(days=1)
    )

    rfm = (
        customer_data.groupby("CustomerID")
        .agg(
            Recency=(
                "InvoiceDate",
                lambda x: (
                    reference_date - x.max()
                ).days
            ),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum")
        )
        .reset_index()
    )

    if len(rfm) < 4:

        st.warning(
            "At least four customers are required for clustering."
        )

        st.stop()

    # Transform data
    features = rfm[
        ["Recency", "Frequency", "Monetary"]
    ].clip(lower=0)

    transformed = np.log1p(features)

    scaler = StandardScaler()

    scaled = scaler.fit_transform(transformed)

    # Select cluster count
    cluster_count = st.slider(
        "Select number of customer clusters",
        min_value=2,
        max_value=min(6, len(rfm) - 1),
        value=min(4, len(rfm) - 1)
    )

    kmeans = KMeans(
        n_clusters=cluster_count,
        random_state=42,
        n_init=10
    )

    rfm["Cluster"] = kmeans.fit_predict(scaled)

    score = silhouette_score(
        scaled,
        rfm["Cluster"]
    )

    st.metric(
        "Silhouette Score",
        f"{score:.3f}"
    )

    summary = (
        rfm.groupby("Cluster")
        .agg(
            Customers=("CustomerID", "count"),
            Average_Recency=("Recency", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Average_Monetary=("Monetary", "mean")
        )
        .reset_index()
    )

    summary["Value_Score"] = (
        summary["Average_Frequency"].rank(pct=True)
        +
        summary["Average_Monetary"].rank(pct=True)
        -
        summary["Average_Recency"].rank(pct=True)
    )

    ranked = summary.sort_values(
        "Value_Score",
        ascending=False
    )

    segment_names = [
        "High Value Customers",
        "Regular Customers",
        "Occasional Customers",
        "Low Value Customers",
        "Other Segment 5",
        "Other Segment 6"
    ]

    mapping = {
        cluster: segment_names[index]
        for index, cluster in enumerate(
            ranked["Cluster"].tolist()
        )
    }

    rfm["Customer_Segment"] = (
        rfm["Cluster"].map(mapping)
    )

    st.subheader("Customer Segment Summary")

    st.dataframe(
        summary,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            rfm,
            names="Customer_Segment",
            title="Customer Distribution",
            hole=0.4
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.scatter(
            rfm,
            x="Frequency",
            y="Monetary",
            color="Customer_Segment",
            title="Customer Clusters"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Customer-Level RFM Results")

    st.dataframe(
        rfm,
        use_container_width=True
    )

    st.download_button(
        "Download Customer Segmentation",
        rfm.to_csv(index=False).encode("utf-8"),
        file_name="customer_segmentation.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# 13. SALES FORECASTING
# --------------------------------------------------

elif page == "Sales Forecasting":

    st.header("🔮 Sales Forecasting")

    monthly = (
        data.set_index("InvoiceDate")
        ["Revenue"]
        .resample("MS")
        .sum()
    )

    monthly = monthly.asfreq(
        "MS",
        fill_value=0
    )

    if len(monthly) < 4:

        st.warning(
            "At least four months of data are required."
        )

        st.stop()

    periods = st.slider(
        "Forecast months",
        min_value=1,
        max_value=6,
        value=3
    )

    try:

        model = ExponentialSmoothing(
            monthly,
            trend="add",
            damped_trend=True,
            initialization_method="estimated"
        )

        fitted_model = model.fit(
            optimized=True
        )

        predictions = fitted_model.forecast(
            periods
        ).clip(lower=0)

        forecast_table = pd.DataFrame({
            "Month": predictions.index,
            "Predicted_Revenue": predictions.values
        })

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=monthly.index,
                y=monthly.values,
                mode="lines+markers",
                name="Historical Revenue"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=predictions.index,
                y=predictions.values,
                mode="lines+markers",
                name="Forecast",
                line=dict(dash="dash")
            )
        )

        fig.update_layout(
            title="Historical Sales and Future Forecast",
            xaxis_title="Month",
            yaxis_title="Revenue (£)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Forecast Results")

        st.dataframe(
            forecast_table,
            use_container_width=True
        )

        st.download_button(
            "Download Forecast",
            forecast_table.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="sales_forecast.csv",
            mime="text/csv"
        )

        st.info(
            "Forecasts are estimates based on historical data. "
            "They should be validated before business decisions."
        )

    except Exception as error:

        st.error(
            f"Forecasting failed: {error}"
        )


# --------------------------------------------------
# 14. REGIONAL ANALYTICS
# --------------------------------------------------

elif page == "Regional Analytics":

    st.header("🌍 Regional Sales Performance")

    regional = (
        data.groupby("Country")
        .agg(
            Revenue=("Revenue", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Units=("Quantity", "sum")
        )
        .reset_index()
        .sort_values(
            "Revenue",
            ascending=False
        )
    )

    fig = px.bar(
        regional.head(20),
        x="Country",
        y="Revenue",
        color="Revenue",
        title="Top 20 Countries by Revenue"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    fig = px.scatter(
        regional,
        x="Orders",
        y="Revenue",
        size="Units",
        hover_name="Country",
        title="Regional Orders vs Revenue"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        regional,
        use_container_width=True
    )


# --------------------------------------------------
# 15. DOWNLOAD REPORTS
# --------------------------------------------------

elif page == "Download Reports":

    st.header("📥 Download Business Reports")

    summary = pd.DataFrame({
        "Metric": [
            "Total Revenue",
            "Total Orders",
            "Total Customers",
            "Total Products",
            "Average Order Value"
        ],
        "Value": [
            total_revenue,
            total_orders,
            total_customers,
            total_products,
            average_order_value
        ]
    })

    st.subheader("Business Performance Summary")

    st.dataframe(
        summary,
        use_container_width=True
    )

    # Create Excel workbook in memory
    excel_buffer = BytesIO()

    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl"
    ) as writer:

        summary.to_excel(
            writer,
            sheet_name="Business KPIs",
            index=False
        )

        data.to_excel(
            writer,
            sheet_name="Cleaned Sales Data",
            index=False
        )

        (
            data.groupby("Year_Month")["Revenue"]
            .sum()
            .reset_index()
        ).to_excel(
            writer,
            sheet_name="Monthly Revenue",
            index=False
        )

        (
            data.groupby("Country")["Revenue"]
            .sum()
            .reset_index()
        ).to_excel(
            writer,
            sheet_name="Regional Sales",
            index=False
        )

    st.download_button(
        label="📊 Download Complete Excel Report",
        data=excel_buffer.getvalue(),
        file_name="Ecommerce_Business_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    st.download_button(
        label="📄 Download Cleaned Sales CSV",
        data=data.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="cleaned_sales_data.csv",
        mime="text/csv"
    )

    st.success(
        "Your business reports are ready for download!"
    )


# --------------------------------------------------
# 16. WEBSITE FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#aab2c8;">

    <h4>E-Commerce Sales Intelligence Platform</h4>

    Built using Python, Streamlit, Pandas,
    Plotly and Machine Learning.

    <p>Educational and business analytics project.</p>

    </div>
    """,
    unsafe_allow_html=True
)
