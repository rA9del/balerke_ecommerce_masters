from __future__ import annotations

import argparse
import json

from .inventory import (
    DEFAULT_FEATURE_PRESET,
    DEFAULT_MODEL,
    DEFAULT_TARGET_MODE,
    train_inventory_model,
    train_inventory_model_from_run,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an inventory recommendation artifact and save it to disk."
    )
    parser.add_argument(
        "--data-file",
        dest="data_files",
        action="append",
        required=True,
        help="Path to monthly CSV file. Repeat the argument for multiple files.",
    )
    parser.add_argument(
        "--artifact-path",
        required=True,
        help="Where to write the serialized artifact (.pkl).",
    )
    parser.add_argument("--test-weeks", type=int, default=4)
    parser.add_argument("--min-train-weeks", type=int, default=8)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--feature-preset", default=DEFAULT_FEATURE_PRESET)
    parser.add_argument("--target-mode", default=DEFAULT_TARGET_MODE, choices=["raw", "log1p"])
    parser.add_argument(
        "--run-dir",
        help="Optional existing experiment directory. If set, the best config from metrics_summary.csv is reused.",
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-memory-log", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.run_dir:
        artifacts = train_inventory_model_from_run(
            data_files=args.data_files,
            run_dir=args.run_dir,
            test_weeks=args.test_weeks,
            min_train_weeks=args.min_train_weeks,
            show_progress=not args.no_progress,
            log_memory=not args.no_memory_log,
        )
    else:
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
    artifact_path = artifacts.save(args.artifact_path)
    min_date, max_date = artifacts.date_bounds()
    print(
        json.dumps(
            {
                "artifact_path": str(artifact_path),
                "model": artifacts.model_name,
                "feature_preset": artifacts.feature_preset,
                "target_mode": artifacts.target_mode,
                "n_products": len(artifacts.product_catalog()),
                "date_min": min_date,
                "date_max": max_date,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
