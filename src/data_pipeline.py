"""Dataset ingestion and conservative, auditable cleaning."""

from __future__ import annotations

import re
from io import BytesIO

import pandas as pd


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read the first sheet of a CSV or Excel upload into a dataframe."""
    name = uploaded_file.name.lower()
    content = BytesIO(uploaded_file.getvalue())
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(content)
    if name.endswith(".csv"):
        return pd.read_csv(content)
    raise ValueError("Only CSV, XLSX, and XLS files are supported.")


def _standardize_column(name: object, position: int) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return cleaned or f"column_{position + 1}"


def _unique_columns(columns: pd.Index) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for position, column in enumerate(columns):
        base = _standardize_column(column, position)
        seen[base] = seen.get(base, 0) + 1
        result.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    return result


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Normalize column names, infer safe data types, fill gaps, and remove duplicate rows."""
    if df.empty:
        raise ValueError("The uploaded file has no data rows.")
    cleaned = df.copy()
    original_rows = len(cleaned)
    cleaned.columns = _unique_columns(cleaned.columns)
    cleaned = cleaned.dropna(axis=1, how="all")
    before_duplicates = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    initial_duplicates_removed = before_duplicates - len(cleaned)
    changes = []
    filled_total = 0

    for column in cleaned.columns:
        series = cleaned[column]
        missing_before = int(series.isna().sum())
        original_type = str(series.dtype)
        if series.dtype == object:
            stripped = series.astype("string").str.strip().replace("", pd.NA)
            numeric = pd.to_numeric(stripped.str.replace(",", "", regex=False), errors="coerce")
            if stripped.notna().sum() and numeric.notna().sum() / stripped.notna().sum() >= 0.8:
                cleaned[column] = numeric
            else:
                parsed_dates = pd.to_datetime(stripped, errors="coerce", format="mixed")
                if stripped.notna().sum() and parsed_dates.notna().sum() / stripped.notna().sum() >= 0.8:
                    cleaned[column] = parsed_dates
                else:
                    cleaned[column] = stripped
        if pd.api.types.is_numeric_dtype(cleaned[column]):
            fill_value = cleaned[column].median()
            if pd.isna(fill_value):
                fill_value = 0
        elif pd.api.types.is_datetime64_any_dtype(cleaned[column]):
            fill_value = cleaned[column].dropna().min()
        else:
            modes = cleaned[column].mode(dropna=True)
            fill_value = modes.iloc[0] if not modes.empty else "Unknown"
        cleaned[column] = cleaned[column].fillna(fill_value)
        filled_total += missing_before
        changes.append({"column": column, "original_type": original_type, "final_type": str(cleaned[column].dtype), "missing_filled": missing_before})

    rows_before_final_deduplication = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    audit = {
        "original_rows": original_rows,
        "duplicates_removed": initial_duplicates_removed + rows_before_final_deduplication - len(cleaned),
        "missing_values_filled": filled_total,
        "final_rows": len(cleaned),
        "column_changes": pd.DataFrame(changes),
    }
    return cleaned, audit
