"""Natural-language analytics assistant with an optional OpenAI response layer."""

from __future__ import annotations

import re

import pandas as pd


MEASURE_ALIASES = {
    "sale": ("sales", "sale", "revenue", "amount", "order_value", "value", "price"),
    "sales": ("sales", "sale", "revenue", "amount", "order_value", "value", "price"),
    "revenue": ("revenue", "sales", "sale", "amount", "order_value", "value"),
    "profit": ("profit", "margin", "earnings"),
    "quantity": ("quantity", "qty", "units", "items", "orders"),
    "orders": ("orders", "order_id", "quantity", "qty"),
}


def _find_column(question: str, columns: list[str], aliases: tuple[str, ...] = ()) -> str | None:
    """Match direct names first, then business-friendly aliases such as sale -> amount."""
    normalized = question.lower().replace("_", " ")
    for column in columns:
        readable = column.replace("_", " ").lower()
        if re.search(rf"\b{re.escape(readable)}\b", normalized):
            return column
    for alias in aliases:
        for column in columns:
            if alias in column.replace("_", " ").lower():
                return column
    return None


def answer_question(question: str, df: pd.DataFrame, profile: dict, api_key: str | None = None) -> str:
    """Answer common business questions locally; optionally polish with an LLM later."""
    normalized = question.lower()
    target = _find_column(normalized, profile["numeric_columns"])
    dimension = _find_column(normalized, profile["categorical_columns"])
    for business_term, aliases in MEASURE_ALIASES.items():
        if business_term in normalized and target is None:
            target = _find_column(normalized, profile["numeric_columns"], aliases)
    if dimension is None:
        dimension = _find_column(normalized, profile["categorical_columns"])
    if "missing" in normalized:
        total = int(df.isna().sum().sum())
        return f"After cleaning, the active dataset has **{total} missing values**. The Data Quality tab contains the full cleaning audit."
    if target and dimension and any(word in normalized for word in ("highest", "top", "best", "by", "most", "leading")):
        summary = df.groupby(dimension, dropna=False)[target].sum().sort_values(ascending=False)
        return f"**{summary.index[0]}** is highest for **{target.replace('_', ' ')}** when grouped by **{dimension.replace('_', ' ')}**, with a total of **{summary.iloc[0]:,.2f}**."
    if target and "average" in normalized:
        return f"The average **{target.replace('_', ' ')}** is **{df[target].mean():,.2f}** across {len(df):,} records."
    if target and any(word in normalized for word in ("total", "sum")):
        return f"The total **{target.replace('_', ' ')}** is **{df[target].sum():,.2f}**."
    requested_metric = next((term for term in MEASURE_ALIASES if re.search(rf"\b{term}\b", normalized)), None)
    requested_group = next((term for term in ("region", "category", "city", "state", "channel", "customer") if re.search(rf"\b{term}\b", normalized)), None)
    if requested_metric or requested_group:
        missing = []
        if requested_metric and target is None:
            missing.append(f"a numeric **{requested_metric}** field")
        if requested_group and dimension is None:
            missing.append(f"a **{requested_group}** field")
        if missing:
            return f"I cannot answer that reliably because this dataset does not contain {' and '.join(missing)}. I will not substitute a different column. Available fields include: {', '.join(df.columns[:15])}."
    available = ", ".join(df.columns[:12])
    return f"I can answer totals, averages, top groups, and data-quality questions. Try naming a field such as: {available}."
