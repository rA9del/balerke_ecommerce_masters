from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from .analysis import attach_demand_buckets, grouped_metrics, prediction_frame
from .config import ExperimentConfig
from .data import add_features, build_weekly_demand_from_files, temporal_split
from .features import make_dataset_bundle, resolve_feature_names
from .metrics import regression_metrics
from .models import build_model, fit_and_predict
from .runtime import get_logger, log_memory, maybe_tqdm, maybe_warn_about_input_size


def tuning_specs() -> list[dict]:
    return [
        {
            "experiment_id": "rf_01",
            "model": "random_forest",
            "feature_preset": "temporal_product_behavioral",
            "target_mode": "raw",
            "params": {"n_estimators": 300, "max_depth": 14, "min_samples_leaf": 2},
        },
        {
            "experiment_id": "rf_02",
            "model": "random_forest",
            "feature_preset": "temporal_product_behavioral",
            "target_mode": "log1p",
            "params": {"n_estimators": 300, "max_depth": 14, "min_samples_leaf": 2},
        },
        {
            "experiment_id": "rf_03",
            "model": "random_forest",
            "feature_preset": "full_existing",
            "target_mode": "raw",
            "params": {"n_estimators": 300, "max_depth": 14, "min_samples_leaf": 2},
        },
        {
            "experiment_id": "rf_04",
            "model": "random_forest",
            "feature_preset": "full_existing",
            "target_mode": "log1p",
            "params": {"n_estimators": 300, "max_depth": 14, "min_samples_leaf": 2},
        },
        {
            "experiment_id": "xgb_01",
            "model": "xgboost",
            "feature_preset": "temporal_product_behavioral",
            "target_mode": "raw",
            "params": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.9, "colsample_bytree": 0.9},
        },
        {
            "experiment_id": "xgb_02",
            "model": "xgboost",
            "feature_preset": "temporal_product_behavioral",
            "target_mode": "raw",
            "params": {"n_estimators": 600, "learning_rate": 0.03, "max_depth": 7, "subsample": 0.9, "colsample_bytree": 0.9},
        },
        {
            "experiment_id": "xgb_03",
            "model": "xgboost",
            "feature_preset": "temporal_product_behavioral",
            "target_mode": "log1p",
            "params": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.9, "colsample_bytree": 0.9},
        },
        {
            "experiment_id": "xgb_04",
            "model": "xgboost",
            "feature_preset": "full_existing",
            "target_mode": "raw",
            "params": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.9, "colsample_bytree": 0.9},
        },
        {
            "experiment_id": "xgb_05",
            "model": "xgboost",
            "feature_preset": "full_existing",
            "target_mode": "log1p",
            "params": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.9, "colsample_bytree": 0.9},
        },
        {
            "experiment_id": "xgb_06",
            "model": "xgboost",
            "feature_preset": "full_existing",
            "target_mode": "log1p",
            "params": {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 7, "subsample": 0.85, "colsample_bytree": 0.85},
        },
    ]


def _write_frame(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(path)


def _write_intermediate_outputs(output_dir: Path, rows: list[dict], pred_frames: list[pl.DataFrame], bucket_frames: list[pl.DataFrame]) -> None:
    results = pl.DataFrame(rows)
    ranking = results.filter(pl.col("status") == "ok").sort(["rmse", "mae", "train_seconds"])
    predictions = pl.concat(pred_frames, how="diagonal_relaxed") if pred_frames else pl.DataFrame()
    buckets = pl.concat(bucket_frames, how="diagonal_relaxed") if bucket_frames else pl.DataFrame()
    _write_frame(results, output_dir / "tuning_results.csv")
    _write_frame(ranking, output_dir / "tuning_ranking.csv")
    _write_frame(predictions, output_dir / "tuning_predictions.csv")
    _write_frame(buckets, output_dir / "tuning_bucket_metrics.csv")


def run_tuning(config: ExperimentConfig) -> dict[str, str]:
    logger = get_logger()
    output_dir = config.output_path
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting hyperparameter tuning run")
    maybe_warn_about_input_size(
        logger,
        config.data_files,
        warning_ratio=config.memory_warning_ratio,
        enabled=config.log_memory,
    )
    log_memory(logger, "tuning_start", enabled=config.log_memory)

    weekly = add_features(
        build_weekly_demand_from_files(
            config.data_files,
            logger=logger,
            show_progress=config.show_progress,
            log_memory_usage=config.log_memory,
        )
    )
    train_frame, test_frame, test_weeks = temporal_split(
        weekly,
        test_weeks=config.test_weeks,
        min_train_weeks=config.min_train_weeks,
    )

    rows: list[dict] = []
    pred_frames: list[pl.DataFrame] = []
    bucket_frames: list[pl.DataFrame] = []

    specs = tuning_specs()
    iterator = maybe_tqdm(specs, enabled=config.show_progress, desc="Tuning", unit="run")
    for spec in iterator:
        logger.info(
            "Tuning run started | %s | model=%s | preset=%s | target=%s",
            spec["experiment_id"],
            spec["model"],
            spec["feature_preset"],
            spec["target_mode"],
        )
        feature_names = resolve_feature_names(train_frame, spec["feature_preset"])
        dataset = make_dataset_bundle(train_frame, test_frame, feature_names)
        builder = lambda random_state, spec=spec: build_model(
            spec["model"],
            random_state=random_state,
            overrides=dict(spec["params"]),
        )
        result = fit_and_predict(
            spec["model"],
            builder,
            dataset.X_train,
            dataset.y_train_raw,
            dataset.X_test,
            target_mode=spec["target_mode"],
            random_state=config.random_state,
        )
        if result.skipped_reason:
            rows.append(
                {
                    "experiment_id": spec["experiment_id"],
                    "model": spec["model"],
                    "feature_preset": spec["feature_preset"],
                    "target_mode": spec["target_mode"],
                    "status": "skipped",
                    "reason": result.skipped_reason,
                    "params_json": json.dumps(spec["params"], sort_keys=True),
                }
            )
            _write_intermediate_outputs(output_dir, rows, pred_frames, bucket_frames)
            continue

        metrics = regression_metrics(dataset.y_test_raw, result.predictions)
        rows.append(
            {
                "experiment_id": spec["experiment_id"],
                "model": spec["model"],
                "feature_preset": spec["feature_preset"],
                "target_mode": spec["target_mode"],
                "status": "ok",
                "reason": "",
                "params_json": json.dumps(spec["params"], sort_keys=True),
                "n_features": len(feature_names),
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "medae": metrics["medae"],
                "r2": metrics["r2"],
                "mape": metrics["mape"],
                "smape": metrics["smape"],
                "train_seconds": result.train_seconds,
                "inference_seconds": result.inference_seconds,
                "model_size_bytes": result.model_size_bytes,
            }
        )
        pred_frame = prediction_frame(dataset.test_frame, result.predictions).with_columns(
            [
                pl.lit(spec["experiment_id"]).alias("experiment_id"),
                pl.lit(spec["model"]).alias("model"),
                pl.lit(spec["feature_preset"]).alias("feature_preset"),
                pl.lit(spec["target_mode"]).alias("target_mode"),
            ]
        )
        pred_frame, _ = attach_demand_buckets(pred_frame, dataset.train_frame)
        pred_frames.append(pred_frame)
        bucket_frames.append(
            grouped_metrics(
                pred_frame,
                "demand_bucket",
                model_name=spec["model"],
                target_mode=spec["target_mode"],
            ).with_columns(
                [
                    pl.lit(spec["experiment_id"]).alias("experiment_id"),
                    pl.lit(spec["feature_preset"]).alias("feature_preset"),
                ]
            )
        )
        logger.info(
            "Tuning run finished | %s | rmse=%.4f | mae=%.4f | r2=%.4f",
            spec["experiment_id"],
            metrics["rmse"],
            metrics["mae"],
            metrics["r2"],
        )
        _write_intermediate_outputs(output_dir, rows, pred_frames, bucket_frames)

    results = pl.read_csv(output_dir / "tuning_results.csv")
    ranking = pl.read_csv(output_dir / "tuning_ranking.csv") if (output_dir / "tuning_ranking.csv").exists() else pl.DataFrame()
    (output_dir / "tuning_specs.json").write_text(json.dumps(specs, indent=2))
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                **config.to_dict(),
                "test_week_starts": test_weeks,
                "n_experiments": len(specs),
            },
            indent=2,
        )
    )
    if ranking.height:
        best = ranking.row(0, named=True)
        (output_dir / "summary.txt").write_text(
            "Best tuning result: "
            f"{best['experiment_id']} ({best['model']}, {best['feature_preset']}, {best['target_mode']}) "
            f"with RMSE={best['rmse']:.4f}, MAE={best['mae']:.4f}, R2={best['r2']:.4f}.\n"
            f"Params: {best['params_json']}\n"
        )
    else:
        (output_dir / "summary.txt").write_text("No successful tuning runs.")

    return {
        "results": str(output_dir / "tuning_results.csv"),
        "ranking": str(output_dir / "tuning_ranking.csv"),
        "predictions": str(output_dir / "tuning_predictions.csv"),
        "buckets": str(output_dir / "tuning_bucket_metrics.csv"),
        "summary": str(output_dir / "summary.txt"),
        "config": str(output_dir / "run_config.json"),
        "specs": str(output_dir / "tuning_specs.json"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run compact hyperparameter tuning experiments.")
    parser.add_argument("--data-file", dest="data_files", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--test-weeks", type=int, default=4)
    parser.add_argument("--min-train-weeks", type=int, default=8)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-memory-log", action="store_true")
    parser.add_argument("--memory-warning-ratio", type=float, default=0.75)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ExperimentConfig(
        data_files=args.data_files,
        output_dir=args.output_dir,
        test_weeks=args.test_weeks,
        min_train_weeks=args.min_train_weeks,
        show_progress=not args.no_progress,
        log_memory=not args.no_memory_log,
        memory_warning_ratio=args.memory_warning_ratio,
    )
    outputs = run_tuning(config)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
