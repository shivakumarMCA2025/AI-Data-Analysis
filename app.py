import streamlit as st
import pandas as pd
import plotly.express as px
from google import genai

st.set_page_config(
    page_title="AI Data Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Data Analysis")
st.write(
    "Upload your sales data, explore charts, "
    "and ask questions using AI."
)

# Sidebar: Gemini API key
with st.sidebar:
    st.header("AI Settings")

    api_key = st.text_input(
        "Gemini API Key",
        type="password"
    )

    st.caption(
        "Get a free API key from Google AI Studio."
    )

# Upload CSV or Excel file
uploaded_file = st.file_uploader(
    "Upload your sales dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is None:
    st.info(
        "Please upload sample_sales_data.csv "
        "to start testing."
    )
    st.stop()

# Read uploaded file
try:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

except Exception as e:
    st.error(f"Unable to read file: {e}")
    st.stop()

if df.empty:
    st.warning("The uploaded file is empty.")
    st.stop()

# Clean column names
df.columns = df.columns.astype(str).str.strip()

# Dataset overview
st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Rows", len(df))
col2.metric("Total Columns", len(df.columns))
col3.metric(
    "Numeric Columns",
    len(df.select_dtypes(include="number").columns)
)
col4.metric(
    "Missing Values",
    int(df.isna().sum().sum())
)

# Show data
st.subheader("Data Preview")
st.dataframe(df, use_container_width=True)

# Data quality
with st.expander("Data Quality Report"):
    quality = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Missing Values": df.isna().sum(),
        "Unique Values": df.nunique()
    })

    st.dataframe(
        quality,
        use_container_width=True
    )

# Chart builder
st.subheader("Interactive Chart Builder")

numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

all_columns = df.columns.tolist()

if numeric_columns:

    c1, c2, c3 = st.columns(3)

    chart_type = c1.selectbox(
        "Chart Type",
        ["Bar", "Line", "Scatter", "Histogram", "Pie"]
    )

    x_column = c2.selectbox(
        "Category / X Axis",
        all_columns
    )

    y_column = c3.selectbox(
        "Value / Y Axis",
        numeric_columns
    )

    try:
        if chart_type == "Bar":

            if x_column in numeric_columns:
                chart_data = df[[x_column, y_column]].dropna()
            else:
                chart_data = (
                    df.groupby(x_column, dropna=False)[y_column]
                    .sum()
                    .reset_index()
                    .sort_values(y_column, ascending=False)
                )

            fig = px.bar(
                chart_data,
                x=x_column,
                y=y_column,
                title=f"{y_column} by {x_column}"
            )

        elif chart_type == "Line":

            fig = px.line(
                df,
                x=x_column,
                y=y_column,
                title=f"{y_column} over {x_column}"
            )

        elif chart_type == "Scatter":

            if x_column not in numeric_columns:
                st.warning(
                    "Choose a numeric column for the X axis."
                )
                st.stop()

            fig = px.scatter(
                df,
                x=x_column,
                y=y_column
            )

        elif chart_type == "Histogram":

            fig = px.histogram(
                df,
                x=y_column,
                title=f"Distribution of {y_column}"
            )

        else:

            if x_column in numeric_columns:
                st.warning(
                    "Choose a categorical column for a pie chart."
                )
                st.stop()

            chart_data = (
                df.groupby(x_column, dropna=False)[y_column]
                .sum()
                .reset_index()
            )

            fig = px.pie(
                chart_data,
                names=x_column,
                values=y_column
            )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Chart error: {e}")

else:
    st.warning("No numeric columns found for charts.")

# AI Data Analysis
st.subheader("Ask Your Data with AI")

question = st.text_area(
    "Enter your question",
    placeholder="Which product has the highest revenue?"
)

if st.button("Ask AI", type="primary"):

    if not api_key:
        st.error(
            "Please enter your Gemini API key in the sidebar."
        )

    elif not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            # Calculate summaries from the full dataset
            numeric_summary = (
                df.describe()
                .to_string()
            )

            # Include exact group totals when possible
            group_summary = ""

            if "Product" in df.columns and "Revenue" in df.columns:
                product_sales = (
                    df.groupby("Product")["Revenue"]
                    .sum()
                    .sort_values(ascending=False)
                    .to_string()
                )

                group_summary += (
                    "\nRevenue by Product:\n"
                    + product_sales
                )

            if "Region" in df.columns and "Revenue" in df.columns:
                region_sales = (
                    df.groupby("Region")["Revenue"]
                    .sum()
                    .sort_values(ascending=False)
                    .to_string()
                )

                group_summary += (
                    "\nRevenue by Region:\n"
                    + region_sales
                )

            prompt = f"""
You are a professional data analyst.

Answer the user's question using the dataset
statistics and summaries provided below.

Do not invent numbers.
If the information is not available, say so.
Explain the answer in simple English.

Dataset columns:
{list(df.columns)}

Number of rows:
{len(df)}

Numeric summary:
{numeric_summary}

Calculated group summaries:
{group_summary}

User question:
{question}
"""

            client = genai.Client(
                api_key=api_key.strip()
            )

            with st.spinner("AI is analyzing your data..."):

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )

            st.success("AI Analysis Result")

            st.markdown(response.text)

        except Exception as e:
            st.error(f"AI request failed: {e}")

st.caption(
    "AI Data Analysis | Python, Pandas, Streamlit, "
    "Plotly and Gemini"
)