from __future__ import annotations

import gc
import logging
from pathlib import Path

import polars as pl

from .runtime import log_memory, maybe_tqdm


def validate_input_files(files: list[str]) -> list[str]:
    existing = [str(Path(path).expanduser()) for path in files if Path(path).expanduser().exists()]
    missing = [str(Path(path).expanduser()) for path in files if not Path(path).expanduser().exists()]
    if missing:
        raise FileNotFoundError(
            "Some input files were not found:\n" + "\n".join(missing)
        )
    if not existing:
        raise FileNotFoundError("No input files were provided.")
    return existing


def build_weekly_demand_from_files(
    files: list[str],
    *,
    logger: logging.Logger,
    show_progress: bool,
    log_memory_usage: bool,
) -> pl.DataFrame:
    weekly_parts: list[pl.DataFrame] = []
    validated_files = validate_input_files(files)
    iterator = maybe_tqdm(
        validated_files,
        enabled=show_progress,
        desc="Aggregating monthly CSVs",
        unit="file",
    )

    for path in iterator:
        logger.info("Reading and aggregating %s", path)
        log_memory(logger, "before_file_aggregation", enabled=log_memory_usage)
        monthly_weekly = (
            pl.scan_csv(path)
            .filter(pl.col("event_type") == "purchase")
            .with_columns(
                [
                    pl.col("event_time")
                    .str.replace(" UTC", "", literal=True)
                    .str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S")
                    .alias("event_time")
                ]
            )
            .with_columns(
                [
                    pl.col("event_time").dt.truncate("1w").alias("week_start"),
                    pl.col("event_time").dt.month().alias("month"),
                    pl.col("event_time").dt.week().alias("week_of_year"),
                ]
            )
            .group_by(["product_id", "category_code", "brand", "week_start"])
            .agg(
                [
                    pl.len().alias("demand"),
                    pl.col("price").first().alias("price"),
                    pl.col("month").first().alias("month"),
                    pl.col("week_of_year").first().alias("week_of_year"),
                ]
            )
            .collect(engine="streaming")
        )
        weekly_parts.append(monthly_weekly)
        logger.info(
            "Finished %s: %d weekly rows",
            Path(path).name,
            monthly_weekly.height,
        )
        log_memory(logger, "after_file_aggregation", enabled=log_memory_usage)
        gc.collect()

    logger.info("Combining %d monthly weekly aggregates", len(weekly_parts))
    log_memory(logger, "before_global_weekly_merge", enabled=log_memory_usage)
    weekly = (
        pl.concat(weekly_parts)
        .group_by(["product_id", "category_code", "brand", "week_start"])
        .agg(
            [
                pl.col("demand").sum().alias("demand"),
                pl.col("price").first().alias("price"),
                pl.col("month").first().alias("month"),
                pl.col("week_of_year").first().alias("week_of_year"),
            ]
        )
        .sort(["product_id", "week_start"])
    )
    log_memory(logger, "after_global_weekly_merge", enabled=log_memory_usage)
    del weekly_parts
    gc.collect()

    category_lookup = (
        weekly.select("category_code").unique().sort("category_code").with_row_count("category_id")
    )
    brand_lookup = weekly.select("brand").unique().sort("brand").with_row_count("brand_id")

    return (
        weekly.join(category_lookup, on="category_code", how="left")
        .join(brand_lookup, on="brand", how="left")
        .sort(["product_id", "week_start"])
    )


def add_features(weekly: pl.DataFrame) -> pl.DataFrame:
    return weekly.with_columns(
        [
            pl.col("demand").shift(1).over("product_id").alias("lag_1"),
            pl.col("demand").shift(2).over("product_id").alias("lag_2"),
            pl.col("demand").rolling_mean(window_size=3).over("product_id").alias("rolling_3_mean"),
            pl.col("demand").rolling_std(window_size=3).over("product_id").alias("rolling_3_std"),
        ]
    )


def temporal_split(
    dataset: pl.DataFrame,
    *,
    test_weeks: int,
    min_train_weeks: int,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    ordered_weeks = (
        dataset.select("week_start")
        .unique()
        .sort("week_start")
        .get_column("week_start")
        .to_list()
    )
    if len(ordered_weeks) < (test_weeks + min_train_weeks):
        raise ValueError(
            f"Not enough weekly periods for split: have {len(ordered_weeks)}, "
            f"need at least {test_weeks + min_train_weeks}."
        )

    test_week_values = ordered_weeks[-test_weeks:]
    train = dataset.filter(pl.col("week_start") < min(test_week_values)).drop_nulls()
    test = dataset.filter(pl.col("week_start").is_in(test_week_values)).drop_nulls()
    test_week_strings = [week.isoformat() for week in test_week_values]
    return train, test, test_week_strings
