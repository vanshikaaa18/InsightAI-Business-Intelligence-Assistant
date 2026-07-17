"""Grounded business observations calculated from the active dataset."""

from __future__ import annotations

import pandas as pd

from src.analytics import choose_business_dimension, choose_business_measure


def generate_insights(df: pd.DataFrame, profile: dict) -> list[str]:
    """Create only insights supported by business measures, dimensions, and dates."""
    insights = [f"The dataset contains <b>{len(df):,}</b> clean records across <b>{len(df.columns)}</b> fields."]
    measure, dimension = choose_business_measure(profile), choose_business_dimension(profile)
    if not measure:
        return insights + ["No business measure was inferred automatically. Choose a numeric measure in the Explore tab to continue analysis."]
    readable_measure = measure.replace("_", " ")
    total, average = df[measure].sum(), df[measure].mean()
    insights.append(f"Total <b>{readable_measure}</b> is <b>{total:,.2f}</b>, averaging <b>{average:,.2f}</b> per record.")
    if dimension:
        summary = df.groupby(dimension, dropna=False)[measure].sum().sort_values(ascending=False)
        leader, leader_value = summary.index[0], summary.iloc[0]
        share = leader_value / total if total else 0
        insights.append(f"<b>{leader}</b> is the leading {dimension.replace('_', ' ')}, generating <b>{leader_value:,.2f}</b> or <b>{share:.1%}</b> of total {readable_measure}.")
    if profile["datetime_columns"]:
        date_column = profile["datetime_columns"][0]
        monthly = df.assign(_month=df[date_column].dt.to_period("M").astype(str)).groupby("_month")[measure].sum().sort_index()
        if len(monthly) >= 2 and monthly.iloc[-2] != 0:
            change = (monthly.iloc[-1] - monthly.iloc[-2]) / monthly.iloc[-2]
            direction = "increased" if change >= 0 else "decreased"
            insights.append(f"{readable_measure.title()} <b>{direction}</b> by <b>{abs(change):.1%}</b> in the latest month versus the previous month.")
    return insights
