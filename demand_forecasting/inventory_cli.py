from __future__ import annotations

import argparse
import json

from .inventory import (
    DEFAULT_FEATURE_PRESET,
    DEFAULT_MODEL,
    DEFAULT_TARGET_MODE,
    InventoryModelArtifacts,
    train_inventory_model,
    train_inventory_model_from_run,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Return inventory replenishment recommendations for a single product_id."
    )
    parser.add_argument(
        "--data-file",
        dest="data_files",
        action="append",
        help="Path to monthly CSV file. Repeat the argument for multiple files.",
    )
    parser.add_argument("--product-id", type=int, required=True, help="Target product_id.")
    parser.add_argument("--current-stock", type=float, required=True, help="Current on-hand stock.")
    parser.add_argument(
        "--lead-time-weeks",
        type=int,
        required=True,
        help="Supplier lead time in weeks.",
    )
    parser.add_argument(
        "--horizon-weeks",
        type=int,
        help="Forecast horizon in weeks. Defaults to lead time.",
    )
    parser.add_argument(
        "--as-of-date",
        help="Optional decision date in YYYY-MM-DD. Defaults to the latest available week for the product.",
    )
    parser.add_argument(
        "--service-level",
        type=float,
        default=0.95,
        help="Target service level if shortage/holding costs are not supplied.",
    )
    parser.add_argument("--unit-shortage-cost", type=float, help="Unit shortage penalty.")
    parser.add_argument("--unit-holding-cost", type=float, help="Unit holding cost.")
    parser.add_argument("--test-weeks", type=int, default=4, help="Backtest holdout size.")
    parser.add_argument("--min-train-weeks", type=int, default=8, help="Minimum train weeks.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Forecast model to train when --run-dir is not used.",
    )
    parser.add_argument(
        "--feature-preset",
        default=DEFAULT_FEATURE_PRESET,
        help="Feature preset to use when --run-dir is not used.",
    )
    parser.add_argument(
        "--target-mode",
        default=DEFAULT_TARGET_MODE,
        choices=["raw", "log1p"],
        help="Target transform to use when --run-dir is not used.",
    )
    parser.add_argument(
        "--run-dir",
        help="Optional existing experiment directory. When supplied, the best config from metrics_summary.csv is reused.",
    )
    parser.add_argument(
        "--artifact-path",
        help="Optional saved artifact (.pkl). When supplied, no retraining is performed.",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bars.")
    parser.add_argument("--no-memory-log", action="store_true", help="Disable memory logs.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.artifact_path:
        artifacts = InventoryModelArtifacts.load(args.artifact_path)
    elif args.run_dir:
        if not args.data_files:
            raise SystemExit("--data-file is required unless --artifact-path is used.")
        artifacts = train_inventory_model_from_run(
            data_files=args.data_files,
            run_dir=args.run_dir,
            test_weeks=args.test_weeks,
            min_train_weeks=args.min_train_weeks,
            show_progress=not args.no_progress,
            log_memory=not args.no_memory_log,
        )
    else:
        if not args.data_files:
            raise SystemExit("--data-file is required unless --artifact-path is used.")
        artifacts = train_inventory_model(
            data_files=args.data_files,
            model_name=args.model,
            feature_preset=args.feature_preset,
            target_mode=args.target_mode,
            test_weeks=args.test_weeks,
            min_train_weeks=args.min_train_weeks,
            show_progress=not args.no_progress,
            log_memory=not args.no_memory_log,
        )

    recommendation = artifacts.recommend(
        product_id=args.product_id,
        as_of_date=args.as_of_date,
        current_stock=args.current_stock,
        lead_time_weeks=args.lead_time_weeks,
        horizon_weeks=args.horizon_weeks,
        service_level=args.service_level,
        unit_shortage_cost=args.unit_shortage_cost,
        unit_holding_cost=args.unit_holding_cost,
    )
    print(json.dumps(recommendation.to_dict(), indent=2))


if __name__ == "__main__":
    main()
