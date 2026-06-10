from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ann_svm_hybrid.config import ExperimentConfig
from ann_svm_hybrid.pipeline import run_experiment


def _parse_hidden_layers(value: str) -> tuple[int, ...]:
    try:
        hidden_layers = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Hidden layers must be a comma-separated list of integers.") from exc

    if not hidden_layers:
        raise argparse.ArgumentTypeError("At least one hidden layer size must be provided.")

    if any(layer_size <= 0 for layer_size in hidden_layers):
        raise argparse.ArgumentTypeError("Hidden layer sizes must be positive integers.")

    return hidden_layers


def _parse_svr_gamma(value: str) -> str | float:
    lowered = value.strip().lower()
    if lowered in {"scale", "auto"}:
        return lowered

    try:
        numeric_gamma = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("SVR gamma must be 'scale', 'auto', or a numeric value.") from exc

    if numeric_gamma <= 0:
        raise argparse.ArgumentTypeError("SVR gamma must be positive when given as a number.")

    return numeric_gamma


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a professional ANN-SVM hybrid regression framework.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "Dataset.xlsx",
        help="Path to the Excel dataset.",
    )
    parser.add_argument(
        "--sheet",
        default="Data",
        help="Excel worksheet name.",
    )
    parser.add_argument(
        "--target",
        default="Evaporation_mm",
        help="Target column to predict.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Chronological test split fraction.",
    )
    parser.add_argument(
        "--lag-steps",
        type=int,
        default=4,
        help="Number of autoregressive target lags.",
    )
    parser.add_argument(
        "--hidden-layers",
        type=_parse_hidden_layers,
        default=(64, 32),
        help="Comma-separated ANN hidden layer sizes, for example 64,32.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1500,
        help="Maximum ANN training iterations.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0025,
        help="ANN learning rate for Adam optimization.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for ANN training.",
    )
    parser.add_argument(
        "--ann-alpha",
        type=float,
        default=1e-4,
        help="L2 regularization coefficient for the ANN.",
    )
    parser.add_argument(
        "--svr-c",
        type=float,
        default=6.0,
        help="Penalty parameter C for the SVR models.",
    )
    parser.add_argument(
        "--svr-epsilon",
        type=float,
        default=0.08,
        help="Epsilon tube width for the SVR models.",
    )
    parser.add_argument(
        "--svr-gamma",
        type=_parse_svr_gamma,
        default=0.02,
        help="Kernel coefficient for the RBF SVR: 'scale', 'auto', or a numeric value.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        data_path=args.data,
        sheet_name=args.sheet,
        target_column=args.target,
        test_size=args.test_size,
        lag_steps=args.lag_steps,
        hidden_layers=args.hidden_layers,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        ann_alpha=args.ann_alpha,
        svr_c=args.svr_c,
        svr_epsilon=args.svr_epsilon,
        svr_gamma=args.svr_gamma,
        random_seed=args.seed,
        output_dir=PROJECT_ROOT / "outputs",
    )
    run_experiment(config)


if __name__ == "__main__":
    main()
