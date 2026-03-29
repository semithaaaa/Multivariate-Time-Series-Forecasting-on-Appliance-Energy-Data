from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


@dataclass
class FeatureSelectionSummary:
    selected_features: List[str]
    top_feature_importances: List[Tuple[str, float]]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["hour"] = out["date"].dt.hour
    out["month"] = out["date"].dt.month
    out["is_weekend"] = out["WeekStatus"].eq("Weekend").astype(int)

    # Cyclical encodings preserve periodicity for hour/day.
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["Day_of_week"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["Day_of_week"] / 7)

    return out


def add_rolling_and_lag_features(df: pd.DataFrame, target_col: str = "Appliances") -> pd.DataFrame:
    out = df.copy()

    # Shift(1) ensures each engineered feature uses only past information.
    out[f"{target_col}_rolling_mean_1h"] = out[target_col].shift(1).rolling(window=6).mean()
    out[f"{target_col}_rolling_std_1h"] = out[target_col].shift(1).rolling(window=6).std()
    out[f"{target_col}_rolling_mean_3h"] = out[target_col].shift(1).rolling(window=18).mean()
    out[f"{target_col}_rolling_std_3h"] = out[target_col].shift(1).rolling(window=18).std()

    for lag in [1, 3, 6, 12, 18]:
        out[f"{target_col}_lag_{lag}"] = out[target_col].shift(lag)

    return out


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["T_out_x_RH_out"] = out["T_out"] * out["RH_out"]

    for i in range(1, 7):
        t_col = f"T{i}"
        rh_col = f"RH_{i}"
        if t_col in out.columns and rh_col in out.columns:
            out[f"{t_col}_x_{rh_col}"] = out[t_col] * out[rh_col]

    out["delta_T1_Tout"] = out["T1"] - out["T_out"]
    out["delta_RH1_RHout"] = out["RH_1"] - out["RH_out"]

    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)
    out = add_rolling_and_lag_features(out, target_col="Appliances")
    out = add_interaction_features(out)
    out = out.dropna().reset_index(drop=True)
    return out


def select_top_features(
    train_df: pd.DataFrame,
    target_col: str,
    drop_cols: List[str],
    top_k: int = 30,
) -> FeatureSelectionSummary:
    candidates = [c for c in train_df.columns if c not in set(drop_cols + [target_col])]

    X = train_df[candidates]
    y = train_df[target_col]

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        max_depth=16,
    )
    model.fit(X, y)

    importances = list(zip(candidates, model.feature_importances_))
    importances = sorted(importances, key=lambda t: t[1], reverse=True)

    selected = [name for name, _ in importances[:top_k]]

    return FeatureSelectionSummary(
        selected_features=selected,
        top_feature_importances=importances[:15],
    )
