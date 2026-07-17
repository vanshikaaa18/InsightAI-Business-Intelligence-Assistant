"""Streamlit entry point for InsightAI."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import apply_filters, build_kpis, build_profile, build_summary_chart
from src.assistant import answer_question
from src.data_pipeline import clean_dataset, load_uploaded_file
from src.database import DatasetStore
from src.insights import generate_insights
from src.modeling import choose_default_target, infer_task_type, train_model
from src.reporting import build_excel_export, build_markdown_report


BASE_DIR = Path(__file__).resolve().parent
STORE = DatasetStore(BASE_DIR / "database" / "insightai.db")


def reset_workspace() -> None:
    """Clear the active dataset while keeping historical SQLite records."""
    for key in ("dataset", "audit", "dataset_name"):
        st.session_state.pop(key, None)


def money(value: float) -> str:
    return f"{value:,.2f}"


@st.cache_data(show_spinner=False)
def cached_csv_export(dataframe: pd.DataFrame) -> bytes:
    """Create a reusable CSV payload rather than rebuilding it on every interaction."""
    return dataframe.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def cached_excel_export(dataframe: pd.DataFrame, data_profile: pd.DataFrame) -> bytes:
    return build_excel_export(dataframe, data_profile)


@st.cache_data(show_spinner=False)
def cached_report_export(dataframe: pd.DataFrame, dataset_name: str) -> bytes:
    export_profile = build_profile(dataframe)
    report = build_markdown_report(
        dataframe,
        export_profile,
        generate_insights(dataframe, export_profile),
        dataset_name,
    )
    return report.encode("utf-8")


st.set_page_config(page_title="InsightAI | Business Intelligence", page_icon="IA", layout="wide")
appearance = st.radio(
    "Appearance",
    ["Light", "Dark"],
    horizontal=True,
    key="appearance",
    help="Choose a high-contrast light or dark workspace.",
)

with st.sidebar:
    st.title("InsightAI")
    st.caption("AI Business Intelligence Assistant")
    st.caption("Use the Appearance control at the top of the page to switch themes.")
    uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])
    if st.button("Start a new analysis", use_container_width=True):
        reset_workspace()
        st.rerun()
    st.divider()
    st.caption("Your cleaned data is stored locally in SQLite. Uploading a file creates a new dataset snapshot.")

dark_mode = appearance == "Dark"
theme_css = """
<style>
  .stApp { background: radial-gradient(circle at 10% 5%, #153d38 0, transparent 28%), #0d1517; color: #e9f1ed; }
  [data-testid="stSidebar"] { background: #111e20; border-right: 1px solid #29433f; }
  .block-container { max-width: 1380px; padding-top: 2rem; padding-bottom: 3rem; }
  .hero { background: linear-gradient(120deg, #174e48, #102b2d); color: #fbf8ec; border: 1px solid #35665d; border-radius: 18px; padding: 1.6rem 2rem; margin-bottom: 1rem; }
  .hero h1 { margin: 0; font-family: Georgia, serif; letter-spacing: -.04em; }
  .hero p { color: #c5ded4; margin: .45rem 0 0; }
  [data-testid="stMetric"] { background: #152527; border: 1px solid #34514e; border-radius: 12px; padding: .8rem; }
  [data-testid="stMetric"], [data-testid="stMetric"] * { color: #eef7f2 !important; }
  .insight { background: #1a2829; border-left: 4px solid #e0ae4d; border-radius: 6px; padding: .85rem 1rem; margin-bottom: .6rem; }
  .stTabs [data-baseweb="tab-list"] { gap: .35rem; }
  .stTabs [data-baseweb="tab"] { color: #bed0ca; border-radius: 8px 8px 0 0; }
  .stTabs [aria-selected="true"] { color: #f5cb72 !important; background: #1a302e; }
  div[data-testid="stDataFrame"] { border: 1px solid #34514e; border-radius: 10px; overflow: hidden; }
  .stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div { background: #152527 !important; color: #eef7f2 !important; border-color: #466560 !important; }
  .stRadio label, .stRadio p, .stMarkdown, .stMarkdown p { color: #e9f1ed; }
</style>
""" if dark_mode else """
<style>
  .stApp { background: radial-gradient(circle at 10% 5%, #e8f5ef 0, transparent 28%), #f7f7f2; color: #19302d; }
  [data-testid="stSidebar"] { background: #f2f7f4; border-right: 1px solid #d3e0da; }
  .block-container { max-width: 1380px; padding-top: 2rem; padding-bottom: 3rem; }
  .hero { background: linear-gradient(120deg, #123c38, #1e5d54); color: #f8f5e9; border-radius: 18px; padding: 1.6rem 2rem; margin-bottom: 1rem; }
  .hero h1 { margin: 0; font-family: Georgia, serif; letter-spacing: -.04em; }
  .hero p { color: #d2e7dd; margin: .45rem 0 0; }
  [data-testid="stMetric"] { background: #fff; border: 1px solid #d9dfd7; border-radius: 12px; padding: .8rem; }
  [data-testid="stMetric"], [data-testid="stMetric"] * { color: #19302d !important; }
  .insight { background: #fffdf5; border-left: 4px solid #d39a32; border-radius: 6px; padding: .85rem 1rem; margin-bottom: .6rem; }
  .stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; }
  .stTabs [aria-selected="true"] { color: #0e665b !important; background: #e8f2ee; }
  div[data-testid="stDataFrame"] { border: 1px solid #d9dfd7; border-radius: 10px; overflow: hidden; }
  .stRadio label, .stRadio p, .stMarkdown, .stMarkdown p { color: #19302d; }
</style>
"""
st.markdown(theme_css, unsafe_allow_html=True)

if uploaded_file is not None:
    upload_key = f"{uploaded_file.name}-{uploaded_file.size}"
    if st.session_state.get("upload_key") != upload_key:
        try:
            raw_data = load_uploaded_file(uploaded_file)
            cleaned_data, audit = clean_dataset(raw_data)
            dataset_name = STORE.save_dataset(cleaned_data, uploaded_file.name)
            st.session_state.update(
                dataset=cleaned_data,
                audit=audit,
                dataset_name=dataset_name,
                upload_key=upload_key,
            )
            st.success(f"Loaded {len(cleaned_data):,} clean rows into SQLite table `{dataset_name}`.")
        except Exception as exc:
            st.error(f"We could not process this file: {exc}")

st.markdown(
    """
    <section class="hero">
      <h1>Make the next business decision clearer.</h1>
      <p>Upload operational data, inspect its quality, explore performance, and ask focused business questions without writing SQL.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

if "dataset" not in st.session_state:
    st.info("Upload a CSV or Excel workbook from the sidebar to begin. InsightAI supports retail, HR, finance, healthcare, e-commerce, and other tabular datasets.")
    st.stop()

df: pd.DataFrame = st.session_state.dataset
audit = st.session_state.audit
profile = build_profile(df)

tab_overview, tab_explore, tab_data, tab_predict, tab_assistant, tab_report = st.tabs(
    ["Overview", "Explore", "Data Quality", "Predict", "Ask InsightAI", "Export"]
)

with tab_overview:
    st.subheader("Executive overview")
    st.caption(f"Active dataset: `{st.session_state.dataset_name}` | {len(df):,} rows | {len(df.columns):,} columns")
    kpis = build_kpis(df, profile)
    for start in range(0, len(kpis), 2):
        cards = st.columns(2)
        for card, (label, value, note) in zip(cards, kpis[start : start + 2]):
            card.metric(label, value, note)

    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Business insights")
        insights = generate_insights(df, profile)
        for insight in insights:
            st.markdown(f"<div class='insight'>{insight}</div>", unsafe_allow_html=True)
    with right:
        st.subheader("Data profile")
        st.dataframe(profile["columns"], use_container_width=True, hide_index=True)

    chart = build_summary_chart(df, profile, dark_mode=dark_mode)
    if chart is not None:
        st.plotly_chart(chart, use_container_width=True)

with tab_explore:
    st.subheader("Interactive exploration")
    dimensions = profile["categorical_columns"] + profile["datetime_columns"]
    measures = profile["numeric_columns"]
    filter_column = st.selectbox("Filter by", ["No filter"] + dimensions)
    working = df.copy()
    if filter_column != "No filter":
        choices = sorted(df[filter_column].dropna().astype(str).unique().tolist())
        selected = st.multiselect("Keep values", choices, default=choices)
        working = apply_filters(df, filter_column, selected)

    if dimensions and measures:
        chart_type = st.selectbox("Chart", ["Bar", "Line", "Scatter", "Histogram"])
        if chart_type == "Histogram":
            column = st.selectbox("Measure", measures)
            figure = px.histogram(working, x=column, nbins=30, color_discrete_sequence=["#157a6e"])
        elif chart_type == "Scatter":
            x_axis = st.selectbox("X axis", measures, key="scatter_x")
            y_axis = st.selectbox("Y axis", measures, index=min(1, len(measures) - 1), key="scatter_y")
            color = st.selectbox("Colour", ["None"] + dimensions)
            figure = px.scatter(working, x=x_axis, y=y_axis, color=None if color == "None" else color)
        else:
            dimension = st.selectbox("Group by", dimensions)
            measure = st.selectbox("Measure", measures)
            aggregation = st.selectbox("Aggregation", ["sum", "mean", "count"])
            if aggregation == "count":
                summary = working.groupby(dimension, dropna=False).size().reset_index(name="Records")
                value = "Records"
            else:
                summary = working.groupby(dimension, dropna=False)[measure].agg(aggregation).reset_index()
                value = measure
            summary = summary.sort_values(value, ascending=False).head(30)
            figure = px.bar(summary, x=dimension, y=value) if chart_type == "Bar" else px.line(summary, x=dimension, y=value, markers=True)
        figure.update_layout(template="plotly_dark" if dark_mode else "plotly_white", margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(figure, use_container_width=True)
    else:
        st.warning("Add at least one numeric and one categorical/date column to use the chart builder.")

    st.subheader("Filtered records")
    st.dataframe(working, use_container_width=True, hide_index=True, height=360)

with tab_data:
    st.subheader("Cleaning audit")
    audit_cards = st.columns(4)
    audit_cards[0].metric("Original rows", audit["original_rows"])
    audit_cards[1].metric("Duplicates removed", audit["duplicates_removed"])
    audit_cards[2].metric("Missing values filled", audit["missing_values_filled"])
    audit_cards[3].metric("Rows retained", audit["final_rows"])
    st.dataframe(audit["column_changes"], use_container_width=True, hide_index=True)
    st.subheader("SQL query workspace")
    st.caption("Run read-only SELECT queries against the active SQLite table. This keeps exploration safe and reproducible.")
    default_query = f'SELECT * FROM "{st.session_state.dataset_name}" LIMIT 20'
    query = st.text_area("SQL", value=default_query, height=100)
    if st.button("Run query"):
        try:
            st.dataframe(STORE.query(query), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(str(exc))

with tab_predict:
    st.subheader("Predictive modeling workspace")
    st.caption("Train a validation-first baseline model on the uploaded data. This score is measured on unseen rows, not a promise of 99% accuracy.")
    default_target = choose_default_target(df)
    target_column = st.selectbox("Outcome to predict", df.columns, index=df.columns.get_loc(default_target), help="Choose a business outcome such as status, churn, loan_status, sales, or profit.")
    predicted_task = infer_task_type(df[target_column])
    st.info(f"InsightAI detected a **{predicted_task}** task for `{target_column}`. Date columns are excluded from this first baseline to avoid unreliable raw timestamps.")
    if st.button("Train and validate model", type="primary"):
        try:
            with st.spinner("Training on 80% of records and validating on the remaining 20%..."):
                st.session_state.model_result = train_model(df, target_column)
                st.session_state.model_target = target_column
        except Exception as exc:
            st.error(f"Model training could not complete: {exc}")
    if "model_result" in st.session_state:
        result = st.session_state.model_result
        first_metric, second_metric = st.columns(2)
        primary_label, primary_score = result["metrics"]["Primary score"]
        secondary_label, secondary_score = result["metrics"][next(key for key in result["metrics"] if key != "Primary score")]
        first_metric.metric(primary_label, f"{primary_score:.1%}" if result["task_type"] == "classification" else f"{primary_score:.3f}", f"{result['validation_rows']:,} unseen validation rows")
        first_metric.caption("A score near 99% is only credible when it holds on unseen data and makes business sense. Check class balance and leakage before using it.")
        second_metric.metric(secondary_label, f"{secondary_score:.1%}" if result["task_type"] == "classification" else f"{secondary_score:,.3f}", f"{result['train_rows']:,} training rows")
        left, right = st.columns(2)
        with left:
            st.subheader("Most influential features")
            st.plotly_chart(px.bar(result["importance"].sort_values("Importance"), x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#157a6e"]), use_container_width=True)
        with right:
            st.subheader("Validation sample")
            st.dataframe(result["comparison"].head(20), use_container_width=True, hide_index=True)

with tab_assistant:
    st.subheader("Ask InsightAI")
    st.caption("Examples: “Which category has the highest sales?”, “What is the average profit by region?”, or “Are there missing values?”")
    question = st.text_input("Business question")
    if st.button("Ask", type="primary") and question.strip():
        with st.spinner("Reviewing the dataset..."):
            response = answer_question(question, df, profile, api_key=os.getenv("OPENAI_API_KEY"))
        st.markdown(response)
    st.info("Without an API key, InsightAI uses a transparent local analytics assistant. Set `OPENAI_API_KEY` to enable optional LLM-written responses.")

with tab_report:
    st.subheader("Download your analysis")
    st.caption("Exports are generated once and cached, so repeat downloads are immediate.")
    with st.spinner("Preparing export files..."):
        csv_data = cached_csv_export(df)
        excel_data = cached_excel_export(df, profile["columns"])
        report_data = cached_report_export(df, st.session_state.dataset_name)
        profile_data = cached_csv_export(profile["columns"])
    export_columns = st.columns(2)
    export_columns[0].download_button("Download cleaned data (CSV)", csv_data, "insightai_cleaned_data.csv", "text/csv", use_container_width=True)
    export_columns[1].download_button("Download analysis workbook (Excel)", excel_data, "insightai_analysis.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
    export_columns = st.columns(2)
    export_columns[0].download_button("Download business report (Markdown)", report_data, "insightai_business_report.md", "text/markdown", use_container_width=True)
    export_columns[1].download_button("Download data profile (CSV)", profile_data, "insightai_data_profile.csv", "text/csv", use_container_width=True)
