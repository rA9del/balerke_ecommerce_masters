from __future__ import annotations

import argparse
import json

from .config import ExperimentConfig
from .pipeline import run_experiments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run reproducible weekly demand forecasting experiments."
    )
    parser.add_argument(
        "--data-file",
        dest="data_files",
        action="append",
        required=True,
        help="Path to monthly CSV file. Repeat the argument for multiple files.",
    )
    parser.add_argument(
        "--output-dir",
        default="balerke/outputs/default_run",
        help="Directory where experiment artifacts will be written.",
    )
    parser.add_argument(
        "--test-weeks",
        type=int,
        default=4,
        help="Number of final weeks reserved for test evaluation.",
    )
    parser.add_argument(
        "--min-train-weeks",
        type=int,
        default=8,
        help="Minimum number of train weeks required before the test period.",
    )
    parser.add_argument(
        "--top-categories",
        type=int,
        default=10,
        help="Number of most frequent categories to include into per-category analysis.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--no-memory-log",
        action="store_true",
        help="Disable RSS/available RAM logging.",
    )
    parser.add_argument(
        "--memory-warning-ratio",
        type=float,
        default=0.6,
        help="Warn when total input CSV size exceeds this fraction of available RAM.",
    )
    parser.add_argument(
        "--model",
        dest="models_to_run",
        action="append",
        help="Run only selected models. Repeat the flag for multiple models, e.g. --model random_forest --model xgboost.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ExperimentConfig(
        data_files=args.data_files,
        output_dir=args.output_dir,
        test_weeks=args.test_weeks,
        min_train_weeks=args.min_train_weeks,
        top_categories=args.top_categories,
        show_progress=not args.no_progress,
        log_memory=not args.no_memory_log,
        memory_warning_ratio=args.memory_warning_ratio,
        models_to_run=args.models_to_run,
    )
    outputs = run_experiments(config)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
