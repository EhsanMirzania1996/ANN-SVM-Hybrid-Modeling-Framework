from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ann_svm_hybrid.config import ExperimentConfig
from ann_svm_hybrid.data import load_dataset
from ann_svm_hybrid.features import PreparedDataset, build_feature_matrix
from ann_svm_hybrid.metrics import (
    format_metrics_text,
    hybrid_metrics_table,
    model_metrics_table,
    regression_metrics,
)
from ann_svm_hybrid.model import HybridANNSVMRegressor, build_svr


def _split_time_series(
    prepared: PreparedDataset,
    test_size: float,
) -> tuple[slice, slice]:
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")

    sample_count = prepared.X.shape[0]
    test_count = max(1, int(round(sample_count * test_size)))
    train_count = sample_count - test_count

    if train_count <= 0:
        raise ValueError("test_size is too large for the available number of samples.")

    return slice(0, train_count), slice(train_count, sample_count)


def _inverse_transform_target(
    scaler: StandardScaler,
    values: np.ndarray,
) -> np.ndarray:
    return scaler.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()


def _prediction_frame(
    dates: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
    partition: str,
    model_name: str,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Actual": actual,
            "Predicted": predicted,
        }
    )
    frame["Residual"] = frame["Actual"] - frame["Predicted"]
    frame["Partition"] = partition
    frame["Model"] = model_name
    return frame


def _save_ann_loss_curve(loss_curve: list[float], output_path: Path) -> None:
    if not loss_curve:
        return

    plt.figure(figsize=(10, 5))
    plt.plot(np.arange(1, len(loss_curve) + 1), loss_curve, color="#1f77b4", linewidth=2.0)
    plt.xlabel("Iteration")
    plt.ylabel("Training Loss")
    plt.title("ANN Training Loss Curve")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _save_prediction_plot(predictions: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(12, 6))

    train_frame = predictions[predictions["Partition"] == "Train"]
    test_frame = predictions[predictions["Partition"] == "Test"]

    plt.plot(train_frame["Date"], train_frame["Actual"], label="Train Actual", color="#1f77b4", linewidth=1.8)
    plt.plot(train_frame["Date"], train_frame["Predicted"], label="Train Predicted", color="#2ca02c", linewidth=1.5)
    plt.plot(test_frame["Date"], test_frame["Actual"], label="Test Actual", color="#d62728", linewidth=1.8)
    plt.plot(test_frame["Date"], test_frame["Predicted"], label="Test Predicted", color="#ff7f0e", linewidth=1.5)
    plt.xlabel("Date")
    plt.ylabel("Target Value")
    plt.title("Hybrid ANN-SVM Actual vs Predicted Values")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _save_parity_plot(predictions: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(6.5, 6.5))

    train_frame = predictions[predictions["Partition"] == "Train"]
    test_frame = predictions[predictions["Partition"] == "Test"]

    plt.scatter(train_frame["Actual"], train_frame["Predicted"], alpha=0.65, label="Train", color="#1f77b4")
    plt.scatter(test_frame["Actual"], test_frame["Predicted"], alpha=0.75, label="Test", color="#d62728")

    min_value = min(predictions["Actual"].min(), predictions["Predicted"].min())
    max_value = max(predictions["Actual"].max(), predictions["Predicted"].max())
    plt.plot([min_value, max_value], [min_value, max_value], linestyle="--", color="black", linewidth=1.2)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Hybrid ANN-SVM Parity Plot")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _save_model_rmse_plot(metrics_table: pd.DataFrame, output_path: Path) -> None:
    train_rows = metrics_table[metrics_table["Partition"] == "Train"].reset_index(drop=True)
    test_rows = metrics_table[metrics_table["Partition"] == "Test"].reset_index(drop=True)
    positions = np.arange(len(train_rows))
    width = 0.36

    plt.figure(figsize=(9, 5.5))
    plt.bar(positions - width / 2, train_rows["RMSE"], width=width, color="#1f77b4", label="Train")
    plt.bar(positions + width / 2, test_rows["RMSE"], width=width, color="#d62728", label="Test")
    plt.xticks(positions, train_rows["Model"], rotation=12)
    plt.ylabel("RMSE")
    plt.title("RMSE Comparison Across Models")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_experiment(config: ExperimentConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    raw_dataframe = load_dataset(config)
    prepared = build_feature_matrix(raw_dataframe, config)
    train_slice, test_slice = _split_time_series(prepared, config.test_size)

    X_train = prepared.X[train_slice]
    y_train = prepared.y[train_slice]
    X_test = prepared.X[test_slice]
    y_test = prepared.y[test_slice]

    feature_scaler = StandardScaler().fit(X_train)
    target_scaler = StandardScaler().fit(y_train.reshape(-1, 1))

    X_train_scaled = feature_scaler.transform(X_train)
    X_test_scaled = feature_scaler.transform(X_test)
    y_train_scaled = target_scaler.transform(y_train.reshape(-1, 1)).ravel()

    hybrid_model = HybridANNSVMRegressor(config).fit(X_train_scaled, y_train_scaled)
    svr_model = build_svr(config)
    svr_model.fit(X_train_scaled, y_train_scaled)

    train_predictions_by_model = {
        "ANN": _inverse_transform_target(target_scaler, hybrid_model.predict_ann(X_train_scaled)),
        "SVM": _inverse_transform_target(target_scaler, svr_model.predict(X_train_scaled)),
        "Hybrid ANN-SVM": _inverse_transform_target(target_scaler, hybrid_model.predict(X_train_scaled)),
    }
    test_predictions_by_model = {
        "ANN": _inverse_transform_target(target_scaler, hybrid_model.predict_ann(X_test_scaled)),
        "SVM": _inverse_transform_target(target_scaler, svr_model.predict(X_test_scaled)),
        "Hybrid ANN-SVM": _inverse_transform_target(target_scaler, hybrid_model.predict(X_test_scaled)),
    }

    metrics_by_model: dict[str, dict[str, dict[str, float]]] = {}
    prediction_frames: list[pd.DataFrame] = []

    for model_name in train_predictions_by_model:
        train_prediction = train_predictions_by_model[model_name]
        test_prediction = test_predictions_by_model[model_name]

        metrics_by_model[model_name] = {
            "Train": regression_metrics(y_train, train_prediction),
            "Test": regression_metrics(y_test, test_prediction),
        }

        prediction_frames.append(
            _prediction_frame(
                prepared.dates[train_slice],
                y_train,
                train_prediction,
                "Train",
                model_name,
            )
        )
        prediction_frames.append(
            _prediction_frame(
                prepared.dates[test_slice],
                y_test,
                test_prediction,
                "Test",
                model_name,
            )
        )

    comparison_table = model_metrics_table(metrics_by_model)
    hybrid_table = hybrid_metrics_table(
        metrics_by_model["Hybrid ANN-SVM"]["Train"],
        metrics_by_model["Hybrid ANN-SVM"]["Test"],
    )
    comparison_text = format_metrics_text(comparison_table)
    hybrid_text = format_metrics_text(hybrid_table)

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    hybrid_predictions = all_predictions[all_predictions["Model"] == "Hybrid ANN-SVM"].reset_index(drop=True)
    train_predictions = hybrid_predictions[hybrid_predictions["Partition"] == "Train"].reset_index(drop=True)
    test_predictions = hybrid_predictions[hybrid_predictions["Partition"] == "Test"].reset_index(drop=True)

    comparison_table.to_csv(config.output_dir / "model_comparison.csv", index=False)
    hybrid_table.to_csv(config.output_dir / "hybrid_metrics_summary.csv", index=False)
    (config.output_dir / "model_comparison.txt").write_text(comparison_text, encoding="utf-8")
    (config.output_dir / "hybrid_metrics_summary.txt").write_text(hybrid_text, encoding="utf-8")
    all_predictions.to_csv(config.output_dir / "all_predictions.csv", index=False)
    train_predictions.to_csv(config.output_dir / "train_predictions.csv", index=False)
    test_predictions.to_csv(config.output_dir / "test_predictions.csv", index=False)
    pd.DataFrame({"Feature": prepared.feature_names}).to_csv(
        config.output_dir / "feature_columns.csv",
        index=False,
    )
    pd.DataFrame(
        {
            "Iteration": np.arange(1, len(hybrid_model.ann.history.loss_curve) + 1),
            "Loss": hybrid_model.ann.history.loss_curve,
        }
    ).to_csv(config.output_dir / "ann_training_loss.csv", index=False)

    _save_ann_loss_curve(hybrid_model.ann.history.loss_curve, config.output_dir / "ann_loss_curve.png")
    _save_prediction_plot(hybrid_predictions, config.output_dir / "hybrid_predictions_over_time.png")
    _save_parity_plot(hybrid_predictions, config.output_dir / "hybrid_parity_plot.png")
    _save_model_rmse_plot(comparison_table, config.output_dir / "model_rmse_comparison.png")

    experiment_summary = {
        "configuration": config.to_dict(),
        "dataset_rows": int(raw_dataframe.shape[0]),
        "modeling_rows": int(prepared.X.shape[0]),
        "feature_count": int(prepared.X.shape[1]),
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "ann_iterations": int(hybrid_model.ann.history.iterations),
        "ann_final_loss": float(hybrid_model.ann.history.final_loss),
        "metrics_by_model": metrics_by_model,
    }
    (config.output_dir / "experiment_summary.json").write_text(
        json.dumps(experiment_summary, indent=2),
        encoding="utf-8",
    )

    print("\nANN-SVM hybrid experiment completed successfully.")
    print(f"Target column      : {config.target_column}")
    print(f"Dataset path       : {config.data_path}")
    print(f"Total raw rows     : {raw_dataframe.shape[0]}")
    print(f"Modeling rows      : {prepared.X.shape[0]}")
    print(f"Input feature count: {prepared.X.shape[1]}")
    print(f"ANN iterations     : {hybrid_model.ann.history.iterations}")
    print("\nHybrid ANN-SVM metrics")
    print(hybrid_text)
    print("\nANN vs SVM vs Hybrid comparison")
    print(comparison_text)
    print("\nHybrid training prediction preview")
    print(train_predictions.head(config.prediction_preview_rows).to_string(index=False))
    print("\nHybrid testing prediction preview")
    print(test_predictions.head(config.prediction_preview_rows).to_string(index=False))
    print(f"\nSaved outputs to   : {config.output_dir.resolve()}")
