"""Validation-first predictive modeling for uploaded business datasets."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TARGET_HINTS = ("status", "churn", "target", "label", "outcome", "eligible", "approval", "class")
IDENTIFIER_HINTS = ("id", "index", "code", "phone", "postal", "zip", "pincode")


def choose_default_target(df: pd.DataFrame) -> str:
    """Select a likely business outcome instead of defaulting to an identifier."""
    for hint in TARGET_HINTS:
        matched = next((column for column in df.columns if hint in column.lower()), None)
        if matched:
            return matched
    categorical = [column for column in df.columns if not pd.api.types.is_numeric_dtype(df[column]) and 2 <= df[column].nunique() <= 20]
    return categorical[0] if categorical else df.columns[-1]


def infer_task_type(target: pd.Series) -> str:
    """Treat text and low-cardinality targets as classification; otherwise regress."""
    if not pd.api.types.is_numeric_dtype(target) or target.nunique() <= 20:
        return "classification"
    return "regression"


def train_model(df: pd.DataFrame, target_column: str, test_size: float = 0.2) -> dict:
    """Train a baseline random forest and return holdout-only metrics and artifacts."""
    model_df = df.dropna(subset=[target_column]).copy()
    if len(model_df) < 30:
        raise ValueError("At least 30 rows are required for a meaningful validation split.")
    features = [
        column
        for column in model_df.columns
        if column != target_column
        and not pd.api.types.is_datetime64_any_dtype(model_df[column])
        and not any(hint in column.lower() for hint in IDENTIFIER_HINTS)
        and (pd.api.types.is_numeric_dtype(model_df[column]) or model_df[column].nunique() <= 200)
    ]
    if not features:
        raise ValueError("No usable predictor columns remain after excluding the target and date fields.")

    target = model_df[target_column]
    task_type = infer_task_type(target)
    if task_type == "classification" and target.nunique() < 2:
        raise ValueError("Classification needs at least two target classes.")

    X = model_df[features]
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in features if column not in numeric]
    transformer = ColumnTransformer(
        [
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ],
        remainder="drop",
    )
    stratify = target if task_type == "classification" and target.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, target, test_size=test_size, random_state=42, stratify=stratify)
    estimator = (
        RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=1, class_weight="balanced")
        if task_type == "classification"
        else RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=1)
    )
    pipeline = Pipeline([("preprocessing", transformer), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    if task_type == "classification":
        metrics = {
            "Primary score": ("Validation accuracy", accuracy_score(y_test, predictions)),
            "F1 score": ("Weighted F1", f1_score(y_test, predictions, average="weighted")),
        }
        comparison = pd.DataFrame({"Actual": y_test.astype(str), "Predicted": pd.Series(predictions, index=y_test.index).astype(str)}).reset_index(drop=True)
    else:
        metrics = {
            "Primary score": ("Validation R-squared", r2_score(y_test, predictions)),
            "MAE": ("Mean absolute error", mean_absolute_error(y_test, predictions)),
        }
        comparison = pd.DataFrame({"Actual": y_test, "Predicted": predictions}).reset_index(drop=True)

    transformed_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    importance = pd.DataFrame({"Feature": transformed_names, "Importance": pipeline.named_steps["model"].feature_importances_}).sort_values("Importance", ascending=False).head(15)
    return {"task_type": task_type, "metrics": metrics, "comparison": comparison, "importance": importance, "train_rows": len(X_train), "validation_rows": len(X_test)}
