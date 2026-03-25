from __future__ import annotations

import logging
import os
from pathlib import Path

import psutil
from tqdm.auto import tqdm


LOGGER_NAME = "balerke.demand_forecasting"


def get_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def current_memory_gb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 3)


def available_memory_gb() -> float:
    return psutil.virtual_memory().available / (1024 ** 3)


def total_input_size_gb(files: list[str]) -> float:
    return sum(Path(path).stat().st_size for path in files) / (1024 ** 3)


def log_memory(logger: logging.Logger, label: str, *, enabled: bool = True) -> None:
    if not enabled:
        return
    logger.info(
        "%s | rss=%.2f GB | available=%.2f GB",
        label,
        current_memory_gb(),
        available_memory_gb(),
    )


def maybe_warn_about_input_size(
    logger: logging.Logger,
    files: list[str],
    *,
    warning_ratio: float,
    enabled: bool = True,
) -> None:
    if not enabled:
        return
    total_gb = total_input_size_gb(files)
    available_gb = available_memory_gb()
    logger.info("Input CSV size: %.2f GB across %d files", total_gb, len(files))
    if available_gb > 0 and total_gb >= available_gb * warning_ratio:
        logger.warning(
            "Input size is %.2f GB, which is >= %.0f%% of available RAM (%.2f GB). "
            "The pipeline uses per-file weekly aggregation to reduce memory pressure, "
            "but the run may still be heavy.",
            total_gb,
            warning_ratio * 100,
            available_gb,
        )


def maybe_tqdm(iterable, *, enabled: bool, **kwargs):
    if enabled:
        return tqdm(iterable, **kwargs)
    return iterable
