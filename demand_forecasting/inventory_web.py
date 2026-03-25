from __future__ import annotations

import argparse
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from .inventory import InventoryModelArtifacts


def create_app(artifact_path: str | Path) -> Flask:
    app = Flask(__name__, template_folder="templates")
    artifacts = InventoryModelArtifacts.load(artifact_path)
    product_catalog = artifacts.product_catalog()
    min_date, max_date = artifacts.date_bounds()

    @app.get("/")
    def index():
        default_product_id = int(product_catalog[0]["product_id"]) if product_catalog else None
        return render_template(
            "inventory.html",
            products=product_catalog,
            min_date=min_date,
            max_date=max_date,
            default_product_id=default_product_id,
            result=None,
            error=None,
            model_meta={
                "model": artifacts.model_name,
                "feature_preset": artifacts.feature_preset,
                "target_mode": artifacts.target_mode,
            },
            form_values={
                "product_id": default_product_id,
                "as_of_date": max_date,
                "current_stock": 0,
                "lead_time_weeks": 2,
                "service_level": 0.95,
                "unit_shortage_cost": "",
                "unit_holding_cost": "",
            },
        )

    @app.post("/recommend")
    def recommend():
        form_values = {
            "product_id": request.form.get("product_id", type=int),
            "as_of_date": request.form.get("as_of_date", default=max_date, type=str),
            "current_stock": request.form.get("current_stock", type=float, default=0.0),
            "lead_time_weeks": request.form.get("lead_time_weeks", type=int, default=2),
            "service_level": request.form.get("service_level", type=float, default=0.95),
            "unit_shortage_cost": request.form.get("unit_shortage_cost", default="", type=str),
            "unit_holding_cost": request.form.get("unit_holding_cost", default="", type=str),
        }
        try:
            recommendation = artifacts.recommend(
                product_id=form_values["product_id"],
                as_of_date=form_values["as_of_date"],
                current_stock=form_values["current_stock"],
                lead_time_weeks=form_values["lead_time_weeks"],
                service_level=form_values["service_level"],
                unit_shortage_cost=_optional_float(form_values["unit_shortage_cost"]),
                unit_holding_cost=_optional_float(form_values["unit_holding_cost"]),
            )
            return render_template(
                "inventory.html",
                products=product_catalog,
                min_date=min_date,
                max_date=max_date,
                default_product_id=form_values["product_id"],
                result=recommendation.to_dict(),
                error=None,
                model_meta={
                    "model": artifacts.model_name,
                    "feature_preset": artifacts.feature_preset,
                    "target_mode": artifacts.target_mode,
                },
                form_values=form_values,
            )
        except Exception as exc:
            return render_template(
                "inventory.html",
                products=product_catalog,
                min_date=min_date,
                max_date=max_date,
                default_product_id=form_values["product_id"],
                result=None,
                error=str(exc),
                model_meta={
                    "model": artifacts.model_name,
                    "feature_preset": artifacts.feature_preset,
                    "target_mode": artifacts.target_mode,
                },
                form_values=form_values,
            ), 400

    @app.get("/api/products")
    def api_products():
        return jsonify(product_catalog)

    @app.get("/api/recommend")
    def api_recommend():
        recommendation = artifacts.recommend(
            product_id=request.args.get("product_id", type=int),
            as_of_date=request.args.get("as_of_date", default=max_date, type=str),
            current_stock=request.args.get("current_stock", type=float, default=0.0),
            lead_time_weeks=request.args.get("lead_time_weeks", type=int, default=2),
            service_level=request.args.get("service_level", type=float, default=0.95),
            unit_shortage_cost=request.args.get("unit_shortage_cost", type=float),
            unit_holding_cost=request.args.get("unit_holding_cost", type=float),
        )
        return jsonify(recommendation.to_dict())

    return app


def _optional_float(value: str) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local inventory recommendation web UI.")
    parser.add_argument("--artifact-path", required=True, help="Path to the serialized artifact (.pkl).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--debug", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    app = create_app(args.artifact_path)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
