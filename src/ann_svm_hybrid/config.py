from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExperimentConfig:
    data_path: Path
    sheet_name: str = "Data"
    target_column: str = "Evaporation_mm"
    test_size: float = 0.2
    lag_steps: int = 4
    hidden_layers: tuple[int, ...] = (64, 32)
    ann_activation: str = "relu"
    learning_rate: float = 0.0025
    epochs: int = 1500
    batch_size: int = 32
    ann_alpha: float = 1e-4
    svr_kernel: str = "rbf"
    svr_c: float = 6.0
    svr_epsilon: float = 0.08
    svr_gamma: str | float = 0.02
    random_seed: int = 42
    output_dir: Path = Path("outputs")
    excluded_columns: tuple[str, ...] = ("Month_Name",)
    prediction_preview_rows: int = 8

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["data_path"] = str(self.data_path)
        payload["output_dir"] = str(self.output_dir)
        return payload
