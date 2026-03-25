from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


TARGET_COLUMN = "demand"
ID_COLUMNS = ["product_id", "category_code", "brand", "week_start"]

FEATURE_GROUPS: dict[str, list[str]] = {
    "temporal": ["month", "week_of_year"],
    "product": ["price", "category_id", "brand_id"],
    "behavioral": ["lag_1", "lag_2", "rolling_3_mean"],
    "derived": ["rolling_3_std"],
}

ABLATION_PRESETS: dict[str, list[str]] = {
    "temporal_only": ["temporal"],
    "temporal_product": ["temporal", "product"],
    "temporal_product_behavioral": ["temporal", "product", "behavioral"],
    "full_existing": ["temporal", "product", "behavioral", "derived"],
}


@dataclass(slots=True)
class DatasetBundle:
    train_frame: pl.DataFrame
    test_frame: pl.DataFrame
    feature_names: list[str]
    X_train: np.ndarray
    X_test: np.ndarray
    y_train_raw: np.ndarray
    y_test_raw: np.ndarray


def resolve_feature_names(frame: pl.DataFrame, preset_name: str) -> list[str]:
    feature_names: list[str] = []
    for group in ABLATION_PRESETS[preset_name]:
        feature_names.extend([name for name in FEATURE_GROUPS[group] if name in frame.columns])
    return feature_names


def make_dataset_bundle(
    train_frame: pl.DataFrame,
    test_frame: pl.DataFrame,
    feature_names: list[str],
) -> DatasetBundle:
    return DatasetBundle(
        train_frame=train_frame,
        test_frame=test_frame,
        feature_names=feature_names,
        X_train=train_frame.select(feature_names).to_numpy(),
        X_test=test_frame.select(feature_names).to_numpy(),
        y_train_raw=train_frame.get_column(TARGET_COLUMN).to_numpy(),
        y_test_raw=test_frame.get_column(TARGET_COLUMN).to_numpy(),
    )
