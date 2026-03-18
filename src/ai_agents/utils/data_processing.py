"""Data processing utilities."""

import pandas as pd
from typing import Any


def process_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Process a pandas DataFrame and return summary statistics."""
    return {
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "summary_stats": df.describe().to_dict() if len(df) > 0 else {},
    }


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a DataFrame by removing duplicates and handling missing values."""
    df_clean = df.copy()
    df_clean = df_clean.drop_duplicates()
    df_clean = df_clean.fillna(df_clean.mean(numeric_only=True))
    return df_clean


def aggregate_metrics(data: list[dict[str, Any]], group_by: str) -> pd.DataFrame:
    """Aggregate metrics from a list of dictionaries."""
    df = pd.DataFrame(data)
    if group_by in df.columns:
        grouped = df.groupby(group_by).agg({"value": ["mean", "sum", "count"]})
        summary_row = pd.DataFrame(
            {"group": ["total"], "value": [df["value"].sum()]}
        )
        return grouped.append(summary_row, ignore_index=True)
    return df
