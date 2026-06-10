from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_COLUMNS = ["MAE", "RMSE", "R2", "MAPE (%)", "sMAPE (%)", "Bias"]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    observed = np.asarray(y_true, dtype=float).ravel()
    predicted = np.asarray(y_pred, dtype=float).ravel()

    residuals = observed - predicted
    mae = float(np.mean(np.abs(residuals)))
    mse = float(np.mean(residuals**2))
    rmse = float(np.sqrt(mse))
    bias = float(np.mean(predicted - observed))

    denominator = np.sum((observed - observed.mean()) ** 2)
    r2 = float(1.0 - np.sum(residuals**2) / denominator) if denominator != 0 else float("nan")

    safe_observed = np.where(np.abs(observed) < 1e-8, np.nan, observed)
    mape = float(np.nanmean(np.abs(residuals / safe_observed)) * 100.0)

    smape_denominator = np.abs(observed) + np.abs(predicted)
    smape = float(
        np.nanmean(
            np.where(
                smape_denominator < 1e-8,
                np.nan,
                2.0 * np.abs(residuals) / smape_denominator,
            )
        )
        * 100.0
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE (%)": mape,
        "sMAPE (%)": smape,
        "Bias": bias,
    }


def hybrid_metrics_table(
    train_metrics: dict[str, float],
    test_metrics: dict[str, float],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Model": "Hybrid ANN-SVM", "Partition": "Train", **train_metrics},
            {"Model": "Hybrid ANN-SVM", "Partition": "Test", **test_metrics},
        ]
    )


def model_metrics_table(
    metrics_by_model: dict[str, dict[str, dict[str, float]]],
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    model_order = {"ANN": 0, "SVM": 1, "Hybrid ANN-SVM": 2}
    partition_order = {"Train": 0, "Test": 1}

    for model_name, partitions in metrics_by_model.items():
        for partition_name, partition_metrics in partitions.items():
            rows.append(
                {
                    "Model": model_name,
                    "Partition": partition_name,
                    **partition_metrics,
                }
            )

    table = pd.DataFrame(rows)
    table["_ModelOrder"] = table["Model"].map(model_order).fillna(len(model_order))
    table["_PartitionOrder"] = table["Partition"].map(partition_order).fillna(len(partition_order))
    table = table.sort_values(by=["_ModelOrder", "_PartitionOrder", "Model"]).drop(
        columns=["_ModelOrder", "_PartitionOrder"]
    )
    return table.reset_index(drop=True)


def format_metrics_text(table: pd.DataFrame) -> str:
    formatted = table.copy()
    for column in formatted.columns:
        if column not in {"Model", "Partition"}:
            formatted[column] = formatted[column].map(lambda value: f"{value:.6f}")
    return formatted.to_string(index=False)
