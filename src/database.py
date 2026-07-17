"""SQLite persistence with a read-only query surface."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd


class DatasetStore:
    """Store cleaned upload snapshots and expose safe analytical SELECT queries."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    def save_dataset(self, df: pd.DataFrame, source_name: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "_", Path(source_name).stem.lower()).strip("_") or "dataset"
        table_name = f"dataset_{base}"
        with sqlite3.connect(self.database_path) as connection:
            df.to_sql(table_name, connection, if_exists="replace", index=False)
        return table_name

    def query(self, sql: str) -> pd.DataFrame:
        statement = sql.strip().rstrip(";")
        if not statement.lower().startswith(("select", "with", "pragma")):
            raise ValueError("Only read-only SELECT, WITH, and PRAGMA statements are allowed.")
        with sqlite3.connect(self.database_path) as connection:
            return pd.read_sql_query(statement, connection)
