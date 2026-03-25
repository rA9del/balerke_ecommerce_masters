from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import polars as pl

from .inventory import (
    InventoryModelArtifacts,
    train_inventory_model,
    train_inventory_model_from_run,
)
from .runtime import get_logger, maybe_tqdm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute inventory recommendations for all products and export aggregate stats."
    )
    parser.add_argument(
        "--data-file",
        dest="data_files",
        action="append",
        help="Path to monthly CSV file. Repeat the argument for multiple files.",
    )
    parser.add_argument("--artifact-path", help="Saved artifact (.pkl). If supplied, no retraining is performed.")
    parser.add_argument("--run-dir", help="Existing experiment directory to reuse best config from.")
    parser.add_argument("--model", default="random_forest")
    parser.add_argument("--feature-preset", default="full_existing")
    parser.add_argument("--target-mode", default="log1p", choices=["raw", "log1p"])
    parser.add_argument("--test-weeks", type=int, default=4)
    parser.add_argument("--min-train-weeks", type=int, default=8)
    parser.add_argument("--as-of-date", help="Optional decision date in YYYY-MM-DD.")
    parser.add_argument("--lead-time-weeks", type=int, required=True)
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--unit-shortage-cost", type=float)
    parser.add_argument("--unit-holding-cost", type=float)
    parser.add_argument(
        "--current-stock",
        type=float,
        help="If set, the same on-hand stock is used for all products.",
    )
    parser.add_argument(
        "--stock-coverage-weeks",
        type=float,
        default=2.0,
        help="If --current-stock is not set, estimate stock as coverage_weeks * recent demand proxy.",
    )
    parser.add_argument(
        "--stock-demand-basis",
        default="rolling_3_mean",
        choices=["rolling_3_mean", "lag_1", "demand"],
        help="Recent demand proxy used for stock estimation when --current-stock is omitted.",
    )
    parser.add_argument("--output-path", required=True, help="CSV path for per-product recommendations.")
    parser.add_argument(
        "--summary-path",
        help="Optional JSON path for aggregate summary. Defaults to output CSV path with .summary.json suffix.",
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-memory-log", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logger = get_logger()
    artifacts = _load_artifacts(args)

    catalog = artifacts.product_catalog()
    logger.info("Starting batch inventory recommendations for %d products", len(catalog))
    rows: list[dict] = []
    iterator = maybe_tqdm(
        catalog,
        enabled=not args.no_progress,
        desc="Inventory batch",
        unit="product",
    )
    for product in iterator:
        product_id = int(product["product_id"])
        current_stock = (
            float(args.current_stock)
            if args.current_stock is not None
            else _estimated_stock(
                artifacts,
                product_id=product_id,
                as_of_date=args.as_of_date,
                coverage_weeks=float(args.stock_coverage_weeks),
                demand_basis=args.stock_demand_basis,
            )
        )
        recommendation = artifacts.recommend(
            product_id=product_id,
            as_of_date=args.as_of_date,
            current_stock=current_stock,
            lead_time_weeks=args.lead_time_weeks,
            service_level=args.service_level,
            unit_shortage_cost=args.unit_shortage_cost,
            unit_holding_cost=args.unit_holding_cost,
        ).to_dict()
        recommendation["forecast_weekly"] = json.dumps(recommendation["forecast_weekly"])
        recommendation["brand"] = product.get("brand")
        recommendation["category_code"] = product.get("category_code")
        recommendation["stock_input_mode"] = "fixed" if args.current_stock is not None else "coverage"
        recommendation["stock_input_value"] = current_stock
        rows.append(recommendation)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(rows)
    frame.write_csv(output_path)

    summary = _build_summary(
        frame=frame,
        lead_time_weeks=args.lead_time_weeks,
        as_of_date=args.as_of_date,
        stock_input_mode="fixed" if args.current_stock is not None else "coverage",
        stock_input_value=float(args.current_stock) if args.current_stock is not None else float(args.stock_coverage_weeks),
        stock_demand_basis=None if args.current_stock is not None else args.stock_demand_basis,
    )
    summary_path = Path(args.summary_path) if args.summary_path else output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print(
        json.dumps(
            {
                "output_path": str(output_path),
                "summary_path": str(summary_path),
                "n_products": frame.height,
                "high_risk_products": int(frame.filter(pl.col("risk_flag") == "high").height),
                "total_recommended_order": float(frame.get_column("recommended_order").sum()),
            },
            indent=2,
        )
    )


def _load_artifacts(args: argparse.Namespace) -> InventoryModelArtifacts:
    if args.artifact_path:
        return InventoryModelArtifacts.load(args.artifact_path)
    if args.run_dir:
        if not args.data_files:
            raise SystemExit("--data-file is required unless --artifact-path is used.")
        return train_inventory_model_from_run(
            data_files=args.data_files,
            run_dir=args.run_dir,
            test_weeks=args.test_weeks,
            min_train_weeks=args.min_train_weeks,
            show_progress=not args.no_progress,
            log_memory=not args.no_memory_log,
        )
    if not args.data_files:
        raise SystemExit("--data-file is required unless --artifact-path is used.")
    return train_inventory_model(
        data_files=args.data_files,
        model_name=args.model,
        feature_preset=args.feature_preset,
        target_mode=args.target_mode,
        test_weeks=args.test_weeks,
        min_train_weeks=args.min_train_weeks,
        show_progress=not args.no_progress,
        log_memory=not args.no_memory_log,
    )


def _estimated_stock(
    artifacts: InventoryModelArtifacts,
    *,
    product_id: int,
    as_of_date: str | None,
    coverage_weeks: float,
    demand_basis: str,
) -> float:
    product_history = artifacts.history_frame.filter(pl.col("product_id") == product_id).sort("week_start")
    if as_of_date:
        cutoff = datetime.fromisoformat(as_of_date)
        product_history = product_history.filter(pl.col("week_start") <= cutoff)
    if product_history.is_empty():
        raise ValueError(f"No history available for product_id={product_id} on or before {as_of_date}.")
    row = product_history.row(-1, named=True)
    basis_value = row.get(demand_basis)
    if basis_value is None:
        basis_value = row.get("demand") or 0.0
    return max(0.0, float(basis_value) * coverage_weeks)


def _build_summary(
    *,
    frame: pl.DataFrame,
    lead_time_weeks: int,
    as_of_date: str | None,
    stock_input_mode: str,
    stock_input_value: float,
    stock_demand_basis: str | None,
) -> dict:
    risk_counts = {
        row["risk_flag"]: int(row["count"])
        for row in frame.group_by("risk_flag").agg(pl.len().alias("count")).to_dicts()
    }
    demand_bucket_counts = {
        row["demand_bucket"]: int(row["count"])
        for row in frame.group_by("demand_bucket").agg(pl.len().alias("count")).to_dicts()
    }
    return {
        "n_products": frame.height,
        "as_of_date": as_of_date,
        "lead_time_weeks": lead_time_weeks,
        "stock_input_mode": stock_input_mode,
        "stock_input_value": stock_input_value,
        "stock_demand_basis": stock_demand_basis,
        "risk_counts": risk_counts,
        "demand_bucket_counts": demand_bucket_counts,
        "total_recommended_order": float(frame.get_column("recommended_order").sum()),
        "mean_recommended_order": float(frame.get_column("recommended_order").mean()),
        "median_recommended_order": float(frame.get_column("recommended_order").median()),
        "mean_forecast_total": float(frame.get_column("forecast_total").mean()),
        "mean_stockout_risk_now": float(frame.get_column("stockout_risk_now").mean()),
        "mean_stockout_risk_after_order": float(frame.get_column("stockout_risk_after_order").mean()),
        "mean_expected_lost_sales_now": float(frame.get_column("expected_lost_sales_now").mean()),
        "mean_expected_lost_sales_after_order": float(frame.get_column("expected_lost_sales_after_order").mean()),
        "mean_expected_excess_after_order": float(frame.get_column("expected_excess_after_order").mean()),
    }


if __name__ == "__main__":
    main()
