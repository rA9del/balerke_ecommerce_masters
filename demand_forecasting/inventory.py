from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl

from .analysis import attach_demand_buckets, prediction_frame
from .data import add_features, build_weekly_demand_from_files, temporal_split
from .features import resolve_feature_names
from .models import build_model, fit_and_predict
from .runtime import get_logger


DEFAULT_MODEL = "random_forest"
DEFAULT_PRESET = "full_existing"
DEFAULT_TARGET_MODE = "log1p"
DEFAULT_FEATURE_PRESET = DEFAULT_PRESET


@dataclass(slots=True)
class InventoryRecommendation:
    product_id: int
    model: str
    feature_preset: str
    target_mode: str
    as_of_week: str
    lead_time_weeks: int
    horizon_weeks: int
    service_level: float
    current_stock: float
    forecast_total: float
    forecast_weekly: list[float]
    forecast_interval_low: float
    forecast_interval_high: float
    uncertainty_sigma: float
    demand_bucket: str
    safety_stock: float
    reorder_point: float
    recommended_order: float
    order_range_low: float
    order_range_high: float
    stockout_risk_now: float
    stockout_risk_after_order: float
    expected_lost_sales_now: float
    expected_lost_sales_after_order: float
    expected_excess_after_order: float
    risk_flag: str
    unit_shortage_cost: float | None
    unit_holding_cost: float | None
    proxy_cost_now: float | None
    proxy_cost_after_order: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class InventoryModelArtifacts:
    model_name: str
    feature_preset: str
    target_mode: str
    feature_names: list[str]
    fitted_model: Any
    history_frame: pl.DataFrame
    train_reference: pl.DataFrame
    bucket_thresholds: dict[str, float]
    bucket_sigma: dict[str, float]
    global_sigma: float

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "InventoryModelArtifacts":
        path = Path(path)
        with path.open("rb") as handle:
            artifact = pickle.load(handle)
        if not isinstance(artifact, cls):
            raise TypeError(f"Artifact at {path} is not an InventoryModelArtifacts instance.")
        return artifact

    def product_catalog(self) -> list[dict[str, Any]]:
        rows = (
            self.history_frame.select(["product_id", "brand", "category_code"])
            .unique()
            .sort(["brand", "category_code", "product_id"])
            .to_dicts()
        )
        for row in rows:
            row["label"] = (
                f"{row['product_id']} | {row.get('brand') or 'unknown brand'} | "
                f"{row.get('category_code') or 'unknown category'}"
            )
        return rows

    def date_bounds(self) -> tuple[str, str]:
        bounds = self.history_frame.select(
            [
                pl.col("week_start").min().alias("min_week"),
                pl.col("week_start").max().alias("max_week"),
            ]
        ).row(0, named=True)
        return (
            bounds["min_week"].date().isoformat(),
            bounds["max_week"].date().isoformat(),
        )

    def recommend(
        self,
        *,
        product_id: int,
        current_stock: float,
        lead_time_weeks: int,
        as_of_date: str | date | datetime | None = None,
        service_level: float = 0.95,
        horizon_weeks: int | None = None,
        unit_shortage_cost: float | None = None,
        unit_holding_cost: float | None = None,
    ) -> InventoryRecommendation:
        if lead_time_weeks <= 0:
            raise ValueError("lead_time_weeks must be positive.")

        if unit_shortage_cost is not None and unit_holding_cost is not None:
            total = unit_shortage_cost + unit_holding_cost
            if total > 0:
                service_level = float(unit_shortage_cost / total)

        service_level = float(min(max(service_level, 1e-4), 0.9999))
        horizon = int(horizon_weeks or lead_time_weeks)
        latest_row = _product_state_as_of(self.history_frame, product_id, as_of_date)
        weekly_forecast = _recursive_forecast(
            latest_row=latest_row,
            model=self.fitted_model,
            horizon_weeks=horizon,
            feature_names=self.feature_names,
        )
        lead_time_forecast = float(sum(weekly_forecast[:lead_time_weeks]))
        avg_weekly_forecast = float(lead_time_forecast / lead_time_weeks)
        demand_bucket = _bucket_for_value(avg_weekly_forecast, self.bucket_thresholds)
        weekly_sigma = float(self.bucket_sigma.get(demand_bucket, self.global_sigma))
        horizon_sigma = float(max(weekly_sigma * np.sqrt(lead_time_weeks), 1e-9))
        z_value = NormalDist().inv_cdf(service_level)

        interval_low = max(0.0, lead_time_forecast - z_value * horizon_sigma)
        interval_high = max(interval_low, lead_time_forecast + z_value * horizon_sigma)
        safety_stock = max(0.0, z_value * horizon_sigma)
        reorder_point = max(0.0, lead_time_forecast + safety_stock)
        recommended_order = max(0.0, reorder_point - current_stock)
        order_range_low = max(0.0, interval_low - current_stock)
        order_range_high = max(order_range_low, interval_high - current_stock)

        stockout_risk_now = _stockout_risk(lead_time_forecast, horizon_sigma, current_stock)
        stock_after_order = current_stock + recommended_order
        stockout_risk_after_order = _stockout_risk(lead_time_forecast, horizon_sigma, stock_after_order)
        expected_lost_sales_now = _expected_shortage(lead_time_forecast, horizon_sigma, current_stock)
        expected_lost_sales_after_order = _expected_shortage(
            lead_time_forecast,
            horizon_sigma,
            stock_after_order,
        )
        expected_excess_after_order = _expected_excess(lead_time_forecast, horizon_sigma, stock_after_order)
        proxy_cost_now = _proxy_cost(
            expected_lost_sales_now,
            0.0,
            unit_shortage_cost,
            unit_holding_cost,
        )
        proxy_cost_after_order = _proxy_cost(
            expected_lost_sales_after_order,
            expected_excess_after_order,
            unit_shortage_cost,
            unit_holding_cost,
        )

        return InventoryRecommendation(
            product_id=product_id,
            model=self.model_name,
            feature_preset=self.feature_preset,
            target_mode=self.target_mode,
            as_of_week=str(latest_row["week_start"]),
            lead_time_weeks=lead_time_weeks,
            horizon_weeks=horizon,
            service_level=service_level,
            current_stock=float(current_stock),
            forecast_total=lead_time_forecast,
            forecast_weekly=[float(value) for value in weekly_forecast],
            forecast_interval_low=float(interval_low),
            forecast_interval_high=float(interval_high),
            uncertainty_sigma=float(horizon_sigma),
            demand_bucket=demand_bucket,
            safety_stock=float(safety_stock),
            reorder_point=float(reorder_point),
            recommended_order=float(recommended_order),
            order_range_low=float(order_range_low),
            order_range_high=float(order_range_high),
            stockout_risk_now=float(stockout_risk_now),
            stockout_risk_after_order=float(stockout_risk_after_order),
            expected_lost_sales_now=float(expected_lost_sales_now),
            expected_lost_sales_after_order=float(expected_lost_sales_after_order),
            expected_excess_after_order=float(expected_excess_after_order),
            risk_flag=_risk_flag(stockout_risk_now),
            unit_shortage_cost=unit_shortage_cost,
            unit_holding_cost=unit_holding_cost,
            proxy_cost_now=proxy_cost_now,
            proxy_cost_after_order=proxy_cost_after_order,
        )


def train_inventory_model(
    *,
    data_files: list[str],
    model_name: str = DEFAULT_MODEL,
    feature_preset: str = DEFAULT_PRESET,
    target_mode: str = DEFAULT_TARGET_MODE,
    test_weeks: int = 4,
    min_train_weeks: int = 8,
    random_state: int = 42,
    show_progress: bool = False,
    log_memory: bool = False,
) -> InventoryModelArtifacts:
    logger = get_logger()
    weekly = add_features(
        build_weekly_demand_from_files(
            data_files,
            logger=logger,
            show_progress=show_progress,
            log_memory_usage=log_memory,
        )
    )
    history_frame = weekly.drop_nulls().sort(["product_id", "week_start"])
    train_frame, test_frame, _ = temporal_split(
        history_frame,
        test_weeks=test_weeks,
        min_train_weeks=min_train_weeks,
    )
    feature_names = resolve_feature_names(history_frame, feature_preset)
    if not feature_names:
        raise ValueError(f"No features resolved for preset: {feature_preset}")

    eval_result = fit_and_predict(
        model_name,
        lambda seed: build_model(model_name, random_state=seed),
        train_frame.select(feature_names).to_numpy(),
        train_frame.get_column("demand").to_numpy(),
        test_frame.select(feature_names).to_numpy(),
        target_mode=target_mode,
        random_state=random_state,
    )
    if eval_result.skipped_reason or eval_result.fitted_model is None or eval_result.predictions is None:
        raise RuntimeError(eval_result.skipped_reason or "Model training failed.")

    eval_predictions = prediction_frame(test_frame, eval_result.predictions)
    eval_predictions, bucket_thresholds = attach_demand_buckets(eval_predictions, train_frame)
    bucket_sigma = _bucket_sigma_map(eval_predictions)
    global_errors = eval_predictions.get_column("error").to_numpy().astype(float, copy=False)
    global_sigma = float(np.sqrt(np.mean(np.square(global_errors))))

    final_model = build_model(model_name, random_state=random_state)
    final_target = _target_for_mode(history_frame.get_column("demand").to_numpy(), target_mode)
    final_model.fit(history_frame.select(feature_names).to_numpy(), final_target)

    return InventoryModelArtifacts(
        model_name=model_name,
        feature_preset=feature_preset,
        target_mode=target_mode,
        feature_names=feature_names,
        fitted_model=WrappedForecastModel(final_model, target_mode=target_mode),
        history_frame=history_frame,
        train_reference=train_frame,
        bucket_thresholds=bucket_thresholds,
        bucket_sigma=bucket_sigma,
        global_sigma=global_sigma,
    )


def train_inventory_model_from_run(
    *,
    data_files: list[str],
    run_dir: str | Path,
    test_weeks: int = 4,
    min_train_weeks: int = 8,
    random_state: int = 42,
    show_progress: bool = False,
    log_memory: bool = False,
) -> InventoryModelArtifacts:
    run_dir = Path(run_dir)
    metrics_path = run_dir / "metrics_summary.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics_summary.csv was not found in {run_dir}")
    best_row = pl.read_csv(metrics_path).sort(["rmse", "mae"]).row(0, named=True)
    return train_inventory_model(
        data_files=data_files,
        model_name=str(best_row["model"]),
        feature_preset=str(best_row["feature_preset"]),
        target_mode=str(best_row["target_mode"]),
        test_weeks=test_weeks,
        min_train_weeks=min_train_weeks,
        random_state=random_state,
        show_progress=show_progress,
        log_memory=log_memory,
    )


class WrappedForecastModel:
    def __init__(self, model: Any, *, target_mode: str) -> None:
        self.model = model
        self.target_mode = target_mode

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw_pred = np.asarray(self.model.predict(X), dtype=float)
        if self.target_mode == "log1p":
            raw_pred = np.expm1(raw_pred)
        return np.clip(raw_pred, a_min=0.0, a_max=None)


def _target_for_mode(y: np.ndarray, target_mode: str) -> np.ndarray:
    if target_mode == "raw":
        return y.astype(float)
    if target_mode == "log1p":
        return np.log1p(y.astype(float))
    raise ValueError(f"Unsupported target mode: {target_mode}")


def _bucket_sigma_map(frame: pl.DataFrame) -> dict[str, float]:
    rows = (
        frame.group_by("demand_bucket")
        .agg(
            (pl.col("error").pow(2).mean().sqrt()).alias("bucket_sigma"),
        )
        .to_dicts()
    )
    return {str(row["demand_bucket"]): float(row["bucket_sigma"]) for row in rows}


def _latest_product_state(history_frame: pl.DataFrame, product_id: int) -> dict[str, Any]:
    product_history = history_frame.filter(pl.col("product_id") == product_id).sort("week_start")
    if product_history.is_empty():
        raise ValueError(f"product_id={product_id} was not found in the prepared weekly dataset.")
    return product_history.row(-1, named=True)


def _product_state_as_of(
    history_frame: pl.DataFrame,
    product_id: int,
    as_of_date: str | date | datetime | None,
) -> dict[str, Any]:
    product_history = history_frame.filter(pl.col("product_id") == product_id).sort("week_start")
    if product_history.is_empty():
        raise ValueError(f"product_id={product_id} was not found in the prepared weekly dataset.")
    if as_of_date is None:
        return product_history.row(-1, named=True)

    cutoff = _normalize_as_of_date(as_of_date)
    filtered = product_history.filter(pl.col("week_start") <= cutoff)
    if filtered.is_empty():
        first_week = product_history.row(0, named=True)["week_start"].date().isoformat()
        raise ValueError(
            f"No history is available for product_id={product_id} on or before {cutoff.date().isoformat()}. "
            f"First available week is {first_week}."
        )
    return filtered.row(-1, named=True)


def _normalize_as_of_date(value: str | date | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.replace(hour=0, minute=0, second=0, microsecond=0)
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    return datetime.fromisoformat(value).replace(hour=0, minute=0, second=0, microsecond=0)


def _recursive_forecast(
    *,
    latest_row: dict[str, Any],
    model: WrappedForecastModel,
    horizon_weeks: int,
    feature_names: list[str],
) -> list[float]:
    history = [
        float(latest_row["lag_2"]),
        float(latest_row["lag_1"]),
        float(latest_row["demand"]),
    ]
    current_week = latest_row["week_start"]
    static_values = {
        "price": float(latest_row["price"]),
        "category_id": int(latest_row["category_id"]),
        "brand_id": int(latest_row["brand_id"]),
    }
    forecasts: list[float] = []

    for step in range(1, horizon_weeks + 1):
        current_week = current_week + timedelta(days=7)
        lag_1 = history[-1]
        lag_2 = history[-2]
        rolling_window = history[-3:]
        feature_row = {
            "month": int(current_week.month),
            "week_of_year": int(current_week.isocalendar()[1]),
            "price": static_values["price"],
            "category_id": static_values["category_id"],
            "brand_id": static_values["brand_id"],
            "lag_1": lag_1,
            "lag_2": lag_2,
            "rolling_3_mean": float(np.mean(rolling_window)),
            "rolling_3_std": float(np.std(rolling_window, ddof=1)),
        }
        X_next = np.array([[feature_row[name] for name in feature_names]], dtype=float)
        prediction = float(model.predict(X_next)[0])
        forecasts.append(prediction)
        history.append(prediction)

    return forecasts


def _bucket_for_value(value: float, thresholds: dict[str, float]) -> str:
    q33 = float(thresholds["q33"])
    q66 = float(thresholds["q66"])
    if value <= q33:
        return "low"
    if value <= q66:
        return "medium"
    return "high"


def _stockout_risk(mu: float, sigma: float, stock_level: float) -> float:
    if sigma <= 1e-9:
        return 1.0 if mu > stock_level else 0.0
    dist = NormalDist(mu=mu, sigma=sigma)
    return float(max(0.0, min(1.0, 1.0 - dist.cdf(stock_level))))


def _expected_shortage(mu: float, sigma: float, stock_level: float) -> float:
    if sigma <= 1e-9:
        return max(mu - stock_level, 0.0)
    z = (stock_level - mu) / sigma
    phi = NormalDist().pdf(z)
    Phi = NormalDist().cdf(z)
    return float(sigma * phi + (mu - stock_level) * (1.0 - Phi))


def _expected_excess(mu: float, sigma: float, stock_level: float) -> float:
    if sigma <= 1e-9:
        return max(stock_level - mu, 0.0)
    z = (stock_level - mu) / sigma
    phi = NormalDist().pdf(z)
    Phi = NormalDist().cdf(z)
    return float(sigma * phi + (stock_level - mu) * Phi)


def _risk_flag(stockout_risk: float) -> str:
    if stockout_risk >= 0.5:
        return "high"
    if stockout_risk >= 0.2:
        return "medium"
    return "low"


def _proxy_cost(
    expected_lost_sales: float,
    expected_excess: float,
    unit_shortage_cost: float | None,
    unit_holding_cost: float | None,
) -> float | None:
    if unit_shortage_cost is None or unit_holding_cost is None:
        return None
    return float(expected_lost_sales * unit_shortage_cost + expected_excess * unit_holding_cost)
