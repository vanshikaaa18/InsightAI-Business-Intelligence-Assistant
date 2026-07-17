"""Reusable profiling, business-aware KPIs, filtering, and visualizations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px


MEASURE_HINTS = ("sales", "sale", "revenue", "amount", "profit", "margin", "gmv", "value", "qty", "quantity", "units")
DIMENSION_HINTS = ("category", "product", "region", "state", "city", "channel", "segment", "status")
IDENTIFIER_HINTS = ("id", "index", "code", "phone", "postal", "zip", "pincode")


def build_profile(df: pd.DataFrame) -> dict:
    numeric = df.select_dtypes(include="number").columns.tolist()
    datetime = df.select_dtypes(include="datetime").columns.tolist()
    categorical = [column for column in df.columns if column not in numeric + datetime]
    details = pd.DataFrame(
        [{"column": column, "type": str(df[column].dtype), "unique_values": df[column].nunique(), "missing_values": int(df[column].isna().sum())} for column in df.columns]
    )
    return {"numeric_columns": numeric, "datetime_columns": datetime, "categorical_columns": categorical, "columns": details}


def choose_business_measure(profile: dict) -> str | None:
    """Prefer revenue-like measures and never use identifiers as executive metrics."""
    candidates = [column for column in profile["numeric_columns"] if not any(hint in column.lower() for hint in IDENTIFIER_HINTS)]
    for hint in MEASURE_HINTS:
        matched = next((column for column in candidates if hint in column.lower()), None)
        if matched:
            return matched
    return candidates[0] if candidates else None


def choose_business_dimension(profile: dict) -> str | None:
    for hint in DIMENSION_HINTS:
        matched = next((column for column in profile["categorical_columns"] if hint in column.lower()), None)
        if matched:
            return matched
    return profile["categorical_columns"][0] if profile["categorical_columns"] else None


def build_kpis(df: pd.DataFrame, profile: dict) -> list[tuple[str, str, str]]:
    measure = choose_business_measure(profile)
    dimension = choose_business_dimension(profile)
    results = [("Records", f"{len(df):,}", "clean records")]
    if measure:
        label = measure.replace("_", " ").title()
        results.extend([(f"Total {label}", money(df[measure].sum()), "business measure"), (f"Average {label}", money(df[measure].mean()), "per record")])
    else:
        results.append(("Numeric fields", str(len(profile["numeric_columns"])), "available measures"))
    if measure and dimension:
        leading = df.groupby(dimension, dropna=False)[measure].sum().sort_values(ascending=False)
        results.append((f"Top {dimension.replace('_', ' ').title()}", str(leading.index[0]), f"{money(leading.iloc[0])} total"))
    else:
        results.append(("Dimensions", str(len(profile["categorical_columns"])), "available groups"))
    return results[:4]


def money(value: float) -> str:
    return f"{value:,.2f}"


def apply_filters(df: pd.DataFrame, column: str, selected: list[str]) -> pd.DataFrame:
    return df[df[column].astype(str).isin(selected)].copy()


def build_summary_chart(df: pd.DataFrame, profile: dict, dark_mode: bool = False):
    measure, dimension = choose_business_measure(profile), choose_business_dimension(profile)
    if not measure or not dimension:
        return None
    summary = df.groupby(dimension, dropna=False)[measure].sum().sort_values(ascending=False).head(12).reset_index()
    chart = px.bar(summary, x=dimension, y=measure, title=f"{measure.replace('_', ' ').title()} by {dimension.replace('_', ' ').title()}", color_discrete_sequence=["#157a6e"])
    chart.update_layout(template="plotly_dark" if dark_mode else "plotly_white", margin=dict(l=10, r=10, t=50, b=10))
    return chart
