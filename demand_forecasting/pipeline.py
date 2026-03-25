from __future__ import annotations

import gc
import json
from pathlib import Path

import polars as pl

from .analysis import (
    attach_demand_buckets,
    grouped_metrics,
    local_explanations,
    prediction_frame,
    render_text_summary,
    summarise_feature_importance,
    top_category_metrics,
)
from .config import ExperimentConfig
from .data import add_features, build_weekly_demand_from_files, temporal_split
from .features import ABLATION_PRESETS, make_dataset_bundle, resolve_feature_names
from .metrics import regression_metrics
from .models import available_model_builders, fit_and_predict
from .runtime import get_logger, log_memory, maybe_tqdm, maybe_warn_about_input_size


def _write_frame(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(path)


def _concat_frames(frames: list[pl.DataFrame]) -> pl.DataFrame:
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


def run_experiments(config: ExperimentConfig) -> dict[str, str]:
    output_dir = config.output_path
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger()

    logger.info("Starting demand forecasting pipeline")
    maybe_warn_about_input_size(
        logger,
        config.data_files,
        warning_ratio=config.memory_warning_ratio,
        enabled=config.log_memory,
    )
    log_memory(logger, "pipeline_start", enabled=config.log_memory)

    logger.info("Stage 1/5: build weekly demand dataset")
    weekly = add_features(
        build_weekly_demand_from_files(
            config.data_files,
            logger=logger,
            show_progress=config.show_progress,
            log_memory_usage=config.log_memory,
        )
    )
    logger.info("Weekly dataset prepared: %d rows", weekly.height)
    log_memory(logger, "after_feature_engineering", enabled=config.log_memory)

    logger.info("Stage 2/5: temporal split")
    train_frame, test_frame, test_weeks = temporal_split(
        weekly,
        test_weeks=config.test_weeks,
        min_train_weeks=config.min_train_weeks,
    )
    logger.info(
        "Temporal split done: train=%d rows, test=%d rows, test_weeks=%s",
        train_frame.height,
        test_frame.height,
        ",".join(test_weeks),
    )
    log_memory(logger, "after_temporal_split", enabled=config.log_memory)
    del weekly
    gc.collect()

    logger.info("Stage 3/5: initialize available models")
    builders = available_model_builders()
    if config.models_to_run:
        selected = set(config.models_to_run)
        unknown = sorted(selected - set(builders))
        if unknown:
            raise ValueError(
                f"Unknown model(s) requested: {', '.join(unknown)}. "
                f"Available models: {', '.join(sorted(builders))}."
            )
        builders = {name: builder for name, builder in builders.items() if name in selected}
    logger.info("Available models: %s", ", ".join(sorted(builders)))
    metrics_rows: list[dict] = []
    efficiency_rows: list[dict] = []
    skipped_rows: list[dict] = []
    segment_frames: list[pl.DataFrame] = []
    importance_frames: list[pl.DataFrame] = []
    explanation_frames: list[pl.DataFrame] = []
    prediction_frames: list[pl.DataFrame] = []

    experiment_specs = [
        (preset_name, model_name, builder, target_mode)
        for preset_name in ABLATION_PRESETS
        for model_name, builder in builders.items()
        for target_mode in ["raw", "log1p"]
    ]
    logger.info("Stage 4/5: run %d experiment configurations", len(experiment_specs))
    experiment_iterator = maybe_tqdm(
        experiment_specs,
        enabled=config.show_progress,
        desc="Experiments",
        unit="run",
    )

    for preset_name, model_name, builder, target_mode in experiment_iterator:
        feature_names = resolve_feature_names(train_frame, preset_name)
        if not feature_names:
            continue
        dataset = make_dataset_bundle(train_frame, test_frame, feature_names)
        logger.info(
            "Run started | preset=%s | model=%s | target=%s | n_features=%d",
            preset_name,
            model_name,
            target_mode,
            len(feature_names),
        )
        log_memory(logger, "before_model_fit", enabled=config.log_memory)
        result = fit_and_predict(
            model_name,
            builder,
            dataset.X_train,
            dataset.y_train_raw,
            dataset.X_test,
            target_mode=target_mode,
            random_state=config.random_state,
        )
        if result.skipped_reason:
            skipped_rows.append(
                {
                    "feature_preset": preset_name,
                    "model": model_name,
                    "target_mode": target_mode,
                    "reason": result.skipped_reason,
                }
            )
            logger.warning(
                "Run skipped | preset=%s | model=%s | target=%s | reason=%s",
                preset_name,
                model_name,
                target_mode,
                result.skipped_reason,
            )
            continue

        metrics = regression_metrics(dataset.y_test_raw, result.predictions)
        metrics_rows.append(
            {
                "feature_preset": preset_name,
                "model": model_name,
                "target_mode": target_mode,
                "n_train": len(dataset.y_train_raw),
                "n_test": len(dataset.y_test_raw),
                "features": ",".join(feature_names),
                **metrics,
            }
        )
        efficiency_rows.append(
            {
                "feature_preset": preset_name,
                "model": model_name,
                "target_mode": target_mode,
                "train_seconds": result.train_seconds,
                "inference_seconds": result.inference_seconds,
                "inference_ms_per_row": (
                    (result.inference_seconds / len(dataset.y_test_raw)) * 1000
                    if len(dataset.y_test_raw)
                    else None
                ),
                "model_size_bytes": result.model_size_bytes,
            }
        )

        pred_frame = prediction_frame(dataset.test_frame, result.predictions).with_columns(
            [
                pl.lit(preset_name).alias("feature_preset"),
                pl.lit(model_name).alias("model"),
                pl.lit(target_mode).alias("target_mode"),
            ]
        )
        pred_frame, _ = attach_demand_buckets(pred_frame, dataset.train_frame)
        prediction_frames.append(pred_frame)
        segment_frames.append(
            grouped_metrics(
                pred_frame,
                "demand_bucket",
                model_name=model_name,
                target_mode=target_mode,
            ).with_columns(pl.lit(preset_name).alias("feature_preset"))
        )
        segment_frames.append(
            top_category_metrics(
                pred_frame,
                model_name=model_name,
                target_mode=target_mode,
                top_n=config.top_categories,
            ).with_columns(pl.lit(preset_name).alias("feature_preset"))
        )
        importance_frames.append(
            summarise_feature_importance(
                result.fitted_model,
                dataset.X_train,
                dataset.y_train_raw,
                feature_names,
                model_name=model_name,
                target_mode=target_mode,
                permutation_repeats=config.permutation_repeats,
            ).with_columns(pl.lit(preset_name).alias("feature_preset"))
        )
        explanation_frames.append(
            local_explanations(
                pred_frame,
                dataset.test_frame,
                model_name=model_name,
                target_mode=target_mode,
            ).with_columns(pl.lit(preset_name).alias("feature_preset"))
        )
        logger.info(
            "Run finished | preset=%s | model=%s | target=%s | rmse=%.4f | mae=%.4f | train=%.2fs | infer=%.2fs",
            preset_name,
            model_name,
            target_mode,
            metrics["rmse"],
            metrics["mae"],
            result.train_seconds or 0.0,
            result.inference_seconds or 0.0,
        )
        log_memory(logger, "after_model_fit", enabled=config.log_memory)

    logger.info("Stage 5/5: write output artifacts")
    metrics_frame = pl.DataFrame(
        metrics_rows,
        schema={
            "feature_preset": pl.String,
            "model": pl.String,
            "target_mode": pl.String,
            "n_train": pl.Int64,
            "n_test": pl.Int64,
            "features": pl.String,
            "rmse": pl.Float64,
            "mae": pl.Float64,
            "medae": pl.Float64,
            "r2": pl.Float64,
            "mape": pl.Float64,
            "smape": pl.Float64,
        },
        orient="row",
    )
    efficiency_frame = pl.DataFrame(
        efficiency_rows,
        schema={
            "feature_preset": pl.String,
            "model": pl.String,
            "target_mode": pl.String,
            "train_seconds": pl.Float64,
            "inference_seconds": pl.Float64,
            "inference_ms_per_row": pl.Float64,
            "model_size_bytes": pl.Int64,
        },
        orient="row",
    )
    skipped_frame = pl.DataFrame(
        skipped_rows,
        schema={
            "feature_preset": pl.String,
            "model": pl.String,
            "target_mode": pl.String,
            "reason": pl.String,
        },
        orient="row",
    )
    segments_frame = _concat_frames(segment_frames)
    importance_frame = _concat_frames(importance_frames)
    explanations_frame = _concat_frames(explanation_frames)
    predictions_frame = _concat_frames(prediction_frames)

    _write_frame(metrics_frame, output_dir / "metrics_summary.csv")
    _write_frame(efficiency_frame, output_dir / "efficiency_summary.csv")
    _write_frame(segments_frame, output_dir / "segment_metrics.csv")
    _write_frame(importance_frame, output_dir / "feature_importance.csv")
    _write_frame(explanations_frame, output_dir / "local_explanations.csv")
    _write_frame(predictions_frame, output_dir / "test_predictions.csv")
    _write_frame(skipped_frame, output_dir / "skipped_runs.csv")

    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                **config.to_dict(),
                "test_week_starts": test_weeks,
                "available_models": sorted(builders),
                "train_rows": train_frame.height,
                "test_rows": test_frame.height,
            },
            indent=2,
        )
    )
    (output_dir / "summary.txt").write_text(
        render_text_summary(metrics_frame, efficiency_frame, skipped_rows) or "No successful runs."
    )
    logger.info("Artifacts written to %s", output_dir)
    log_memory(logger, "pipeline_end", enabled=config.log_memory)

    return {
        "metrics": str(output_dir / "metrics_summary.csv"),
        "efficiency": str(output_dir / "efficiency_summary.csv"),
        "segments": str(output_dir / "segment_metrics.csv"),
        "importance": str(output_dir / "feature_importance.csv"),
        "explanations": str(output_dir / "local_explanations.csv"),
        "predictions": str(output_dir / "test_predictions.csv"),
        "skipped": str(output_dir / "skipped_runs.csv"),
        "summary": str(output_dir / "summary.txt"),
        "config": str(output_dir / "run_config.json"),
    }
