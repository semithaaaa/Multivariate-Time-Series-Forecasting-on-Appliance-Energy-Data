from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class MissingValueSummary:
    before_missing_count: int
    after_missing_count: int
    strategy: str


@dataclass
class OutlierSummary:
    strategy: str
    columns_capped: int


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load and normalize the raw appliance energy dataset."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    if "date" not in df.columns:
        raise ValueError("Expected a 'date' column in the dataset.")

    df["date"] = pd.to_datetime(df["date"])

    for col in df.columns:
        if col == "date":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)

    # NSM = number of seconds elapsed since midnight.
    df["NSM"] = (
        df["date"].dt.hour * 3600
        + df["date"].dt.minute * 60
        + df["date"].dt.second
    )

    # Requirement uses 0=Sunday ... 6=Saturday.
    df["Day_of_week"] = ((df["date"].dt.dayofweek + 1) % 7).astype(int)
    df["WeekStatus"] = np.where(df["Day_of_week"].isin([0, 6]), "Weekend", "Weekday")

    return df


def split_temporal(df: pd.DataFrame, test_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split to avoid temporal leakage."""
    split_idx = int(len(df) * (1 - test_ratio))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def handle_missing_values(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, MissingValueSummary]:
    """Interpolate then median-impute remaining numeric missing values."""
    before_missing = int(train_df.isna().sum().sum() + test_df.isna().sum().sum())

    train_df = train_df.copy()
    test_df = test_df.copy()

    num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()

    train_df[num_cols] = train_df[num_cols].interpolate(method="linear", limit_direction="both")
    test_df[num_cols] = test_df[num_cols].interpolate(method="linear", limit_direction="both")

    train_medians: Dict[str, float] = train_df[num_cols].median().to_dict()
    train_df[num_cols] = train_df[num_cols].fillna(train_medians)
    test_df[num_cols] = test_df[num_cols].fillna(train_medians)

    after_missing = int(train_df.isna().sum().sum() + test_df.isna().sum().sum())

    summary = MissingValueSummary(
        before_missing_count=before_missing,
        after_missing_count=after_missing,
        strategy="Linear interpolation + train-median imputation",
    )
    return train_df, test_df, summary


def smooth_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    exclude_cols: Tuple[str, ...] = ("date", "WeekStatus"),
) -> Tuple[pd.DataFrame, pd.DataFrame, OutlierSummary]:
    """Smooth numeric columns using exponential moving average to handle noise/outliers without deletion/winsorizing."""
    train_df = train_df.copy()
    test_df = test_df.copy()

    smoothed_cols = 0
    for col in train_df.columns:
        if col in exclude_cols:
            continue
        if not np.issubdtype(train_df[col].dtype, np.number):
            continue
        
        # Apply Exponential Moving Average smoothing
        train_df[col] = train_df[col].ewm(span=5, adjust=False).mean()
        test_df[col] = test_df[col].ewm(span=5, adjust=False).mean()
        smoothed_cols += 1

    summary = OutlierSummary(
        strategy="Exponential Moving Average (span=5) smoothing for outliers",
        columns_capped=smoothed_cols,
    )
    return train_df, test_df, summary
