"""Portable report generation."""

from __future__ import annotations

from io import BytesIO

import pandas as pd


def build_markdown_report(df: pd.DataFrame, profile: dict, insights: list[str], dataset_name: str) -> str:
    lines = [f"# InsightAI Business Report: {dataset_name}", "", "## Dataset Summary", f"- Records: {len(df):,}", f"- Fields: {len(df.columns):,}", "", "## Key Insights"]
    lines.extend(f"- {insight.replace('<b>', '**').replace('</b>', '**')}" for insight in insights)
    lines.extend(["", "## Data Dictionary", profile["columns"].to_markdown(index=False), "", "## Notes", "This report was generated from the cleaned dataset stored locally in SQLite."])
    return "\n".join(lines)


def build_excel_export(df: pd.DataFrame, profile: pd.DataFrame) -> bytes:
    """Create a professional two-sheet Excel export in memory for Streamlit downloads."""
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Cleaned Data", index=False)
        profile.to_excel(writer, sheet_name="Data Profile", index=False)
    return buffer.getvalue()
