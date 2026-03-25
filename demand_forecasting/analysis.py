from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import polars as pl
from sklearn.inspection import permutation_importance

from .metrics import regression_metrics


def prediction_frame(test_frame: pl.DataFrame, predictions: np.ndarray) -> pl.DataFrame:
    predictions = np.asarray(predictions, dtype=np.float64)
    return test_frame.with_columns(
        [
            pl.Series("prediction", predictions, dtype=pl.Float64),
            (pl.Series("prediction", predictions, dtype=pl.Float64) - pl.col("demand"))
            .cast(pl.Float64)
            .alias("error"),
            (pl.Series("prediction", predictions, dtype=pl.Float64) - pl.col("demand"))
            .abs()
            .cast(pl.Float64)
            .alias("abs_error"),
        ]
    )


def attach_demand_buckets(
    frame: pl.DataFrame,
    train_reference: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, float]]:
    quantiles = (
        train_reference.select(
            [
                pl.col("demand").quantile(0.33).alias("q33"),
                pl.col("demand").quantile(0.66).alias("q66"),
            ]
        )
        .to_dicts()[0]
    )
    q33 = float(quantiles["q33"])
    q66 = float(quantiles["q66"])
    bucketed = frame.with_columns(
        pl.when(pl.col("demand") <= q33)
        .then(pl.lit("low"))
        .when(pl.col("demand") <= q66)
        .then(pl.lit("medium"))
        .otherwise(pl.lit("high"))
        .alias("demand_bucket")
    )
    return bucketed, {"q33": q33, "q66": q66}


def grouped_metrics(
    frame: pl.DataFrame,
    group_col: str,
    *,
    model_name: str,
    target_mode: str,
) -> pl.DataFrame:
    rows: list[dict] = []
    for value, chunk in frame.group_by(group_col):
        if isinstance(value, tuple) and len(value) == 1:
            value = value[0]
        y_true = chunk.get_column("demand").to_numpy()
        y_pred = chunk.get_column("prediction").to_numpy()
        metrics = regression_metrics(y_true, y_pred)
        rows.append(
            {
                "model": model_name,
                "target_mode": target_mode,
                "segment": group_col,
                "segment_value": value,
                "n_rows": chunk.height,
                **metrics,
            }
        )
    return pl.DataFrame(rows).sort(["segment", "segment_value"])


def top_category_metrics(
    frame: pl.DataFrame,
    *,
    model_name: str,
    target_mode: str,
    top_n: int,
) -> pl.DataFrame:
    top_categories = (
        frame.group_by("category_code")
        .agg(pl.len().alias("n_rows"))
        .sort("n_rows", descending=True)
        .head(top_n)
        .get_column("category_code")
        .to_list()
    )
    filtered = frame.filter(pl.col("category_code").is_in(top_categories))
    return grouped_metrics(filtered, "category_code", model_name=model_name, target_mode=target_mode)


def summarise_feature_importance(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    *,
    model_name: str,
    target_mode: str,
    permutation_repeats: int,
) -> pl.DataFrame:
    rows: list[dict] = []

    if hasattr(model, "feature_importances_"):
        for feature_name, importance in zip(feature_names, model.feature_importances_):
            rows.append(
                {
                    "model": model_name,
                    "target_mode": target_mode,
                    "importance_type": "native",
                    "feature": feature_name,
                    "importance": float(importance),
                }
            )

    if hasattr(model, "predict"):
        try:
            result = permutation_importance(
                model,
                X_train,
                y_train,
                n_repeats=permutation_repeats,
                random_state=42,
                scoring="neg_mean_absolute_error",
            )
            for feature_name, importance in zip(feature_names, result.importances_mean):
                rows.append(
                    {
                        "model": model_name,
                        "target_mode": target_mode,
                        "importance_type": "permutation_mae",
                        "feature": feature_name,
                        "importance": float(importance),
                    }
                )
        except Exception:
            pass

    return pl.DataFrame(rows) if rows else pl.DataFrame(
        schema={
            "model": pl.String,
            "target_mode": pl.String,
            "importance_type": pl.String,
            "feature": pl.String,
            "importance": pl.Float64,
        }
    )


def local_explanations(
    prediction_df: pl.DataFrame,
    feature_frame: pl.DataFrame,
    *,
    model_name: str,
    target_mode: str,
) -> pl.DataFrame:
    if prediction_df.is_empty():
        return pl.DataFrame()

    ranked = prediction_df.sort("abs_error", descending=True)
    sample_indices = [0, ranked.height // 2, ranked.height - 1]
    rows: list[dict] = []
    for idx in sorted(set(sample_indices)):
        row = ranked.row(idx, named=True)
        feature_row = feature_frame.filter(
            (pl.col("product_id") == row["product_id"]) & (pl.col("week_start") == row["week_start"])
        ).row(0, named=True)
        rows.append(
            {
                "model": model_name,
                "target_mode": target_mode,
                "product_id": row["product_id"],
                "week_start": str(row["week_start"]),
                "actual_demand": row["demand"],
                "predicted_demand": float(row["prediction"]),
                "abs_error": float(row["abs_error"]),
                "price": float(feature_row.get("price")) if feature_row.get("price") is not None else None,
                "lag_1": float(feature_row.get("lag_1")) if feature_row.get("lag_1") is not None else None,
                "lag_2": float(feature_row.get("lag_2")) if feature_row.get("lag_2") is not None else None,
                "rolling_3_mean": (
                    float(feature_row.get("rolling_3_mean"))
                    if feature_row.get("rolling_3_mean") is not None
                    else None
                ),
                "category_code": feature_row.get("category_code"),
                "brand": feature_row.get("brand"),
                "note": "Representative case for manual interpretation. SHAP/LIME can be added if the dependency is available.",
            }
        )
    return pl.DataFrame(rows)


def render_text_summary(
    metrics_frame: pl.DataFrame,
    efficiency_frame: pl.DataFrame,
    skipped_rows: Iterable[dict],
) -> str:
    lines: list[str] = []
    if not metrics_frame.is_empty():
        best = metrics_frame.sort(["rmse", "mae"]).row(0, named=True)
        lines.append(
            "Best RMSE configuration: "
            f"{best['model']} with {best['target_mode']} target "
            f"(RMSE={best['rmse']:.4f}, MAE={best['mae']:.4f}, R2={best['r2']:.4f})."
        )
    if not efficiency_frame.is_empty():
        fastest = efficiency_frame.sort("train_seconds").row(0, named=True)
        lines.append(
            "Fastest training configuration: "
            f"{fastest['model']} with {fastest['target_mode']} target "
            f"(train={fastest['train_seconds']:.4f}s, inference={fastest['inference_seconds']:.4f}s)."
        )
    skipped_rows = list(skipped_rows)
    if skipped_rows:
        lines.append("Skipped model runs:")
        for row in skipped_rows:
            lines.append(f"- {row['model']} / {row['target_mode']}: {row['reason']}")
    return "\n".join(lines)
