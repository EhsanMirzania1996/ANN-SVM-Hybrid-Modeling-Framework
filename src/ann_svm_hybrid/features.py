from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ann_svm_hybrid.config import ExperimentConfig


@dataclass(slots=True)
class PreparedDataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    dates: np.ndarray
    modeling_frame: pd.DataFrame


def build_feature_matrix(
    dataframe: pd.DataFrame,
    config: ExperimentConfig,
) -> PreparedDataset:
    if config.lag_steps < 1:
        raise ValueError("lag_steps must be at least 1.")

    numeric_columns = dataframe.select_dtypes(include="number").columns.tolist()
    excluded_columns = set(config.excluded_columns) | {config.target_column, "Month"}

    base_feature_columns = [
        column for column in numeric_columns if column not in excluded_columns
    ]

    if not base_feature_columns:
        raise ValueError("No numeric predictor columns are available after excluding the target column.")

    target_series = dataframe[config.target_column].to_numpy(dtype=float)
    month_series = dataframe["Month"].to_numpy(dtype=float) if "Month" in dataframe.columns else None
    date_series = (
        dataframe["Date"].to_numpy()
        if "Date" in dataframe.columns
        else np.arange(len(dataframe))
    )

    start_index = max(config.lag_steps, 1)

    if len(dataframe) <= start_index:
        raise ValueError("The dataset is too short for the requested lag_steps configuration.")

    feature_names: list[str] = []
    feature_rows: list[list[float]] = []
    target_values: list[float] = []
    dates: list[object] = []

    base_arrays = {
        column: dataframe[column].to_numpy(dtype=float)
        for column in base_feature_columns
    }

    for index in range(start_index, len(dataframe)):
        row_features: list[float] = []
        row_feature_names: list[str] = []

        for column in base_feature_columns:
            row_features.append(float(base_arrays[column][index]))
            row_feature_names.append(column)

        if month_series is not None:
            angle = 2.0 * np.pi * month_series[index] / 12.0
            row_features.extend([np.sin(angle), np.cos(angle)])
            row_feature_names.extend(["Month_Sin", "Month_Cos"])

        row_features.append(float(index))
        row_feature_names.append("Time_Index")

        history_window = target_series[index - config.lag_steps : index]
        for lag in range(1, config.lag_steps + 1):
            row_features.append(float(target_series[index - lag]))
            row_feature_names.append(f"{config.target_column}_lag_{lag}")

        row_features.extend(
            [
                float(np.mean(history_window)),
                float(np.std(history_window)),
                float(np.min(history_window)),
                float(np.max(history_window)),
            ]
        )
        row_feature_names.extend(
            [
                f"{config.target_column}_lag_mean",
                f"{config.target_column}_lag_std",
                f"{config.target_column}_lag_min",
                f"{config.target_column}_lag_max",
            ]
        )

        if not feature_names:
            feature_names = row_feature_names

        feature_rows.append(row_features)
        target_values.append(float(target_series[index]))
        dates.append(date_series[index])

    modeling_frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Actual": target_values,
        }
    )

    return PreparedDataset(
        X=np.asarray(feature_rows, dtype=float),
        y=np.asarray(target_values, dtype=float),
        feature_names=feature_names,
        dates=np.asarray(dates),
        modeling_frame=modeling_frame,
    )
