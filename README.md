# Demand Forecasting Experimental Pipeline

This directory contains a reproducible version of the weekly demand forecasting workflow that was previously implemented only in [`models.ipynb`](/Users/luckminator/cer/balerke/models.ipynb).

### Data:
```
!wget https://data.rees46.com/datasets/marketplace/2019-Oct.csv.gz #-O /content/drive/MyDrive/balerke_data/2019-Oct.csv.gz
!wget https://data.rees46.com/datasets/marketplace/2019-Nov.csv.gz #-O /content/drive/MyDrive/balerke_data/2019-Nov.csv.gz
!wget https://data.rees46.com/datasets/marketplace/2019-Dec.csv.gz #-O /content/drive/MyDrive/balerke_data/2019-Dec.csv.gz
!wget https://data.rees46.com/datasets/marketplace/2020-Jan.csv.gz #-O /content/drive/MyDrive/balerke_data/2020-Jan.csv.gz
!wget https://data.rees46.com/datasets/marketplace/2020-Feb.csv.gz #-O /content/drive/MyDrive/balerke_data/2020-Feb.csv.gz
!wget https://data.rees46.com/datasets/marketplace/2020-Mar.csv.gz #-O /content/drive/MyDrive/balerke_data/2020-Mar.csv.gz
!wget https://data.rees46.com/datasets/marketplace/2020-Apr.csv.gz #-O /content/drive/MyDrive/balerke_data/2020-Apr.csv.gz
```

## What the pipeline does

- loads monthly e-commerce event CSV files;
- keeps only `purchase` events;
- aggregates demand to weekly `product_id` level;
- builds temporal, product, and behavioral features;
- applies a strict temporal split using the last `N` weeks as test;
- reevaluates the existing model family on `raw` and `log1p` targets;
- logs stage transitions, memory usage, and long-running loops;
- aggregates each monthly CSV to weekly demand before the global merge to reduce memory pressure;
- exports metrics, error-analysis tables, efficiency metrics, feature importance, and representative local cases.

## Run

```bash
./run.sh
```

Shell wrappers are also available:

- `./balerke/run.sh`: baseline experiment run;
- `./balerke/run_tuning.sh`: compact hyperparameter tuning run;
- `./balerke/run_best_retrain.sh`: retrain and save the inventory artifact using the best config from a run directory;
- `./balerke/run_inventory_stats.sh`: compute recommendations and aggregate stats for all products;
- `./balerke/run_site.sh`: start the local dummy inventory site from a saved artifact.

All of these scripts accept overridable environment variables such as `DATA_DIR`, `OUTPUT_DIR`, `RUN_DIR`, `ARTIFACT_PATH`, `HOST`, and `PORT`.

Optional runtime flags:

- `--no-progress`: disable `tqdm` progress bars;
- `--no-memory-log`: disable process RSS / available RAM logging;
- `--memory-warning-ratio 0.6`: warn if input CSV size is large relative to available RAM.

## Outputs

- `metrics_summary.csv`: main quality metrics for each model, feature preset, and target mode;
- `efficiency_summary.csv`: training time, inference time, per-row latency, model size;
- `segment_metrics.csv`: quality metrics by demand buckets and top categories;
- `feature_importance.csv`: native and permutation importance where supported;
- `local_explanations.csv`: representative easy / typical / hard cases for qualitative discussion;
- `test_predictions.csv`: row-level predictions for further analysis;
- `skipped_runs.csv`: models skipped because the dependency is not available or training failed;
- `summary.txt`: compact human-readable summary;
- `run_config.json`: split definition and run configuration.

## Inventory Recommendation CLI

Recommended flow:

1. Train and save the artifact once.
2. Reuse the saved artifact for CLI calls or the local web UI.

Train and save the artifact:

```bash
python -m balerke.demand_forecasting.inventory_train_cli \
  --data-file /path/to/2019-Oct.csv \
  --data-file /path/to/2019-Nov.csv \
  --data-file /path/to/2019-Dec.csv \
  --data-file /path/to/2020-Jan.csv \
  --data-file /path/to/2020-Feb.csv \
  --data-file /path/to/2020-Mar.csv \
  --data-file /path/to/2020-Apr.csv \
  --run-dir balerke/outputs/temporal_split_run \
  --artifact-path balerke/outputs/inventory_artifact.pkl
```

Run a single CLI recommendation without retraining:

```bash
python -m balerke.demand_forecasting.inventory_cli \
  --data-file /path/to/2019-Oct.csv \
  --product-id 1002098 \
  --current-stock 35 \
  --lead-time-weeks 2 \
  --artifact-path balerke/outputs/inventory_artifact.pkl
```

The command trains the selected forecasting setup, forecasts the next `N` weeks for the requested `product_id`, estimates uncertainty from holdout residuals, and returns JSON with:

- weekly and lead-time demand forecast;
- forecast interval;
- `safety_stock` and `reorder_point`;
- `recommended_order` and `order_range`;
- stockout risk before and after ordering;
- expected lost-sales and excess-stock proxies.

If you already know shortage and holding costs, pass `--unit-shortage-cost` and `--unit-holding-cost`; the CLI will derive the target service level from them.

## Local Web UI

Run the local site on top of the saved artifact:

```bash
./run_site.sh
```

The UI provides:

- product dropdown with `product_id + brand + category_code`;
- date picker bounded by the available weekly history;
- stock, lead time, service level, shortage cost, and holding cost inputs;
- output cards for forecast, interval, reorder point, recommended order, and risks.

## Batch Stats For All Products

To compute recommendations for the whole catalog and export aggregate stats:

```bash
./run_inventory_stats.sh
```

This writes:

- per-product recommendation rows to CSV;
- aggregate catalog-level statistics to JSON;
- counts by risk flag and demand bucket;
- totals and averages for recommended order, stockout risk, and proxy shortage/excess metrics.

