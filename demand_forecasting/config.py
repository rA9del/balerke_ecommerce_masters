from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


@dataclass(slots=True)
class ExperimentConfig:
    data_files: list[str]
    output_dir: str = "balerke/outputs/default_run"
    test_weeks: int = 4
    min_train_weeks: int = 8
    random_state: int = 42
    permutation_repeats: int = 5
    top_categories: int = 10
    show_progress: bool = True
    log_memory: bool = True
    memory_warning_ratio: float = 0.6
    models_to_run: Optional[list[str]] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)
