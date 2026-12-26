"""
Data analysis and benchmark reporting utilities using Pandas.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import pandas as pd


REQUIRED_REPORT_COLUMNS = [
    "RAID Type",
    "TotalTime_s",
    "ReadTime_s",
    "WriteTime_s",
    "IOPS_effective",
    "Avg Throughput (MB/s)",
    "Total Access Time",
    "Number of Disks",
    "Dataset Size",
    "Disk Load",
    "Usable Capacity",
    "Rebuild Time",
]

CORE_METRIC_COLUMNS = [
    "RAID Type",
    "TotalTime_s",
    "ReadTime_s",
    "WriteTime_s",
    "IOPS_effective",
]

NUMERIC_SUMMARY_COLUMNS = [
    "TotalTime_s",
    "ReadTime_s",
    "WriteTime_s",
    "IOPS_effective",
    "Avg Throughput (MB/s)",
    "Total Access Time",
    "Rebuild Time",
]


def create_empty_report_df() -> pd.DataFrame:
    """Create an empty report DataFrame with all standard report columns."""
    return pd.DataFrame(columns=REQUIRED_REPORT_COLUMNS)


def validate_report_columns(df: pd.DataFrame, required_cols: Optional[list[str]] = None) -> None:
    """
    Validate that `df` is a Pandas DataFrame containing the required columns.

    Raises:
        TypeError: If `df` is not a pandas.DataFrame.
        ValueError: If any required column is missing.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    cols_to_check = required_cols if required_cols is not None else CORE_METRIC_COLUMNS
    missing = [col for col in cols_to_check if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required column(s): {missing}")


def append_run(df: Optional[pd.DataFrame], run_info_dict: dict[str, Any]) -> pd.DataFrame:
    """
    Append a single simulation run record to `df` and return the updated DataFrame.

    Missing optional fields are preserved as None/NaN rather than fabricated.
    """
    if not isinstance(run_info_dict, dict):
        raise TypeError("run_info_dict must be a dictionary.")
    if "RAID Type" not in run_info_dict:
        raise ValueError("run_info_dict must include 'RAID Type'.")

    if df is None or (isinstance(df, pd.DataFrame) and df.empty and len(df.columns) == 0):
        base_df = create_empty_report_df()
    else:
        validate_report_columns(df, required_cols=["RAID Type"])
        base_df = df.copy()
        for col in REQUIRED_REPORT_COLUMNS:
            if col not in base_df.columns:
                base_df[col] = None

    row = {col: run_info_dict.get(col, None) for col in base_df.columns}
    for key, val in run_info_dict.items():
        if key not in row:
            row[key] = val
            base_df[key] = None

    new_row_df = pd.DataFrame([row], columns=base_df.columns)
    if base_df.empty:
        return new_row_df.reset_index(drop=True)
    return pd.concat([base_df, new_row_df], ignore_index=True)


def save_report_csv(df: pd.DataFrame, path: str) -> str:
    """
    Validate and export the benchmark report DataFrame to a CSV file.

    Returns:
        The resolved output file path.
    """
    validate_report_columns(df, required_cols=CORE_METRIC_COLUMNS)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    df.to_csv(path, index=False)
    return os.path.abspath(path)


def summary_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute mean, standard deviation, and median for timing and IOPS metrics.

    Handles empty DataFrames and missing/non-numeric values gracefully.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    if df.empty:
        return {
            "count": 0,
            "metrics": {},
            "by_raid": {},
        }

    metrics_summary: dict[str, dict[str, Optional[float]]] = {}
    for col in NUMERIC_SUMMARY_COLUMNS:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        metrics_summary[col] = {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
            "median": float(series.median()),
            "min": float(series.min()),
            "max": float(series.max()),
        }

    by_raid: dict[str, dict[str, dict[str, Optional[float]]]] = {}
    if "RAID Type" in df.columns:
        for raid_type, group in df.groupby("RAID Type", dropna=True):
            raid_stats: dict[str, dict[str, Optional[float]]] = {}
            for col in NUMERIC_SUMMARY_COLUMNS:
                if col not in group.columns:
                    continue
                series = pd.to_numeric(group[col], errors="coerce").dropna()
                if series.empty:
                    continue
                raid_stats[col] = {
                    "mean": float(series.mean()),
                    "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
                    "median": float(series.median()),
                }
            by_raid[str(raid_type)] = raid_stats

    return {
        "count": int(len(df)),
        "metrics": metrics_summary,
        "by_raid": by_raid,
    }
