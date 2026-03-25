from __future__ import annotations

import importlib
import os
import pickle
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


@dataclass(slots=True)
class ModelRunResult:
    model_name: str
    target_mode: str
    fitted_model: object | None
    predictions: np.ndarray | None
    train_seconds: float | None
    inference_seconds: float | None
    model_size_bytes: int | None
    skipped_reason: str | None = None


def _transform_target(y: np.ndarray, mode: str) -> np.ndarray:
    if mode == "raw":
        return y.astype(float)
    if mode == "log1p":
        return np.log1p(y.astype(float))
    raise ValueError(f"Unsupported target mode: {mode}")


def _inverse_transform_target(y: np.ndarray, mode: str) -> np.ndarray:
    if mode == "raw":
        return y
    if mode == "log1p":
        return np.expm1(y)
    raise ValueError(f"Unsupported target mode: {mode}")


class SubsampledRegressor:
    def __init__(self, base_model, *, max_train_rows: int | None, random_state: int) -> None:
        self.base_model = base_model
        self.max_train_rows = max_train_rows
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.max_train_rows is not None and len(X) > self.max_train_rows:
            rng = np.random.default_rng(self.random_state)
            indices = rng.choice(len(X), size=self.max_train_rows, replace=False)
            X = X[indices]
            y = y[indices]
        self.base_model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.base_model.predict(X)


def available_model_builders() -> dict[str, callable]:
    builders: dict[str, callable] = {}
    for model_name in available_model_names():
        builders[model_name] = lambda random_state, model_name=model_name: build_model(
            model_name,
            random_state=random_state,
        )
    return builders


def available_model_names() -> list[str]:
    names = ["random_forest", "knn", "svr"]
    if importlib.util.find_spec("xgboost") is not None:
        names.append("xgboost")
    if importlib.util.find_spec("torch") is not None:
        names.append("lstm")
    return names


def _default_n_jobs() -> int:
    raw_value = os.environ.get("BALERKE_N_JOBS", "2")
    try:
        value = int(raw_value)
    except ValueError:
        value = 2
    return max(1, value)


def build_model(
    model_name: str,
    *,
    random_state: int,
    overrides: dict[str, Any] | None = None,
):
    overrides = overrides or {}

    if model_name == "random_forest":
        params = {
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 2,
            "n_jobs": _default_n_jobs(),
            "random_state": random_state,
        }
        params.update(overrides)
        return RandomForestRegressor(**params)

    if model_name == "knn":
        params = {
            "n_neighbors": 25,
            "weights": "distance",
            "p": 2,
        }
        params.update(overrides)
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(**params)),
            ]
        )

    if model_name == "svr":
        max_train_rows = overrides.pop("max_train_rows", 30000)
        params = {
            "C": 3.0,
            "epsilon": 0.1,
            "kernel": "rbf",
            "gamma": "scale",
            "cache_size": 512,
        }
        params.update(overrides)
        return SubsampledRegressor(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", SVR(**params)),
                ]
            ),
            max_train_rows=max_train_rows,
            random_state=random_state,
        )

    if model_name == "xgboost":
        if importlib.util.find_spec("xgboost") is None:
            raise ImportError("xgboost is not installed in the current environment.")
        import xgboost as xgb

        params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "objective": "reg:squarederror",
            "n_jobs": _default_n_jobs(),
            "random_state": random_state,
        }
        params.update(overrides)
        return xgb.XGBRegressor(**params)

    if model_name == "lstm":
        if importlib.util.find_spec("torch") is None:
            raise ImportError("torch is not installed in the current environment.")
        params = {
            "hidden_dim": 32,
            "epochs": 12,
            "batch_size": 512,
            "patience": 3,
            "learning_rate": 0.001,
            "dropout": 0.15,
            "val_ratio": 0.15,
            "weight_decay": 1e-5,
        }
        params.update(overrides)
        return TorchLSTMRegressor(random_state=random_state, **params)

    raise ValueError(f"Unknown model name: {model_name}")


class TorchLSTMRegressor:
    def __init__(
        self,
        random_state: int,
        *,
        hidden_dim: int = 32,
        epochs: int = 12,
        batch_size: int = 512,
        patience: int = 3,
        learning_rate: float = 0.001,
        dropout: float = 0.15,
        val_ratio: float = 0.15,
        weight_decay: float = 1e-5,
    ) -> None:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(random_state)
        self._torch = torch
        self._nn = nn
        self._DataLoader = DataLoader
        self._TensorDataset = TensorDataset
        self.model = None
        self.input_dim = None
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.val_ratio = val_ratio
        self.weight_decay = weight_decay

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        torch = self._torch
        nn = self._nn
        DataLoader = self._DataLoader
        TensorDataset = self._TensorDataset

        class SimpleLSTM(nn.Module):
            def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
                super().__init__()
                self.lstm = nn.LSTM(
                    input_dim,
                    hidden_dim,
                    num_layers=2,
                    dropout=dropout,
                    batch_first=True,
                )
                self.norm = nn.LayerNorm(hidden_dim)
                self.dropout = nn.Dropout(dropout)
                self.fc = nn.Linear(hidden_dim, 1)

            def forward(self, inputs):
                outputs, _ = self.lstm(inputs)
                outputs = self.norm(outputs[:, -1, :])
                outputs = self.dropout(outputs)
                return self.fc(outputs)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.x_mean = X.mean(axis=0, keepdims=True)
        self.x_std = np.where(X.std(axis=0, keepdims=True) < 1e-8, 1.0, X.std(axis=0, keepdims=True))
        X_scaled = ((X - self.x_mean) / self.x_std).astype(np.float32)
        self.y_mean = float(np.mean(y))
        self.y_std = float(np.std(y)) if float(np.std(y)) > 1e-8 else 1.0
        y_scaled = ((y - self.y_mean) / self.y_std).astype(np.float32)

        n_samples = len(X_scaled)
        n_val = max(1, int(n_samples * self.val_ratio)) if n_samples >= 10 else 0
        if n_val > 0:
            X_train, X_val = X_scaled[:-n_val], X_scaled[-n_val:]
            y_train, y_val = y_scaled[:-n_val], y_scaled[-n_val:]
        else:
            X_train, y_train = X_scaled, y_scaled
            X_val = y_val = None

        train_dataset = TensorDataset(
            torch.from_numpy(X_train.reshape(X_train.shape[0], 1, X_train.shape[1])),
            torch.from_numpy(y_train),
        )
        loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        self.input_dim = X.shape[1]
        self.model = SimpleLSTM(self.input_dim, self.hidden_dim, self.dropout).to(device)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = nn.MSELoss()

        if X_val is not None:
            X_val_tensor = torch.from_numpy(X_val.reshape(X_val.shape[0], 1, X_val.shape[1])).to(device)
            y_val_tensor = torch.from_numpy(y_val).to(device)

        best_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0
        for _ in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                optimizer.zero_grad()
                predictions = self.model(batch_x).squeeze(-1)
                loss = criterion(predictions, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1

            monitored_loss = epoch_loss / max(n_batches, 1)
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_predictions = self.model(X_val_tensor).squeeze(-1)
                    monitored_loss = float(criterion(val_predictions, y_val_tensor).item())

            if monitored_loss + 1e-6 < best_loss:
                best_loss = monitored_loss
                best_state = deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self.device = device

    def predict(self, X: np.ndarray) -> np.ndarray:
        torch = self._torch
        X_scaled = ((X - self.x_mean) / self.x_std).astype(np.float32)
        X_seq = torch.from_numpy(X_scaled.reshape(X_scaled.shape[0], 1, X_scaled.shape[1])).to(self.device)
        with torch.no_grad():
            predictions = self.model(X_seq).squeeze(-1).cpu().numpy()
        return predictions * self.y_std + self.y_mean


def _build_lstm_wrapper(random_state: int) -> TorchLSTMRegressor:
    return TorchLSTMRegressor(random_state=random_state)


def fit_and_predict(
    model_name: str,
    builder: callable,
    X_train: np.ndarray,
    y_train_raw: np.ndarray,
    X_test: np.ndarray,
    *,
    target_mode: str,
    random_state: int,
) -> ModelRunResult:
    try:
        model = builder(random_state)
    except Exception as exc:
        return ModelRunResult(
            model_name=model_name,
            target_mode=target_mode,
            fitted_model=None,
            predictions=None,
            train_seconds=None,
            inference_seconds=None,
            model_size_bytes=None,
            skipped_reason=f"Model initialization failed: {exc}",
        )

    y_train = _transform_target(y_train_raw, target_mode)
    train_start = time.perf_counter()
    try:
        model.fit(X_train, y_train)
    except Exception as exc:
        return ModelRunResult(
            model_name=model_name,
            target_mode=target_mode,
            fitted_model=None,
            predictions=None,
            train_seconds=None,
            inference_seconds=None,
            model_size_bytes=None,
            skipped_reason=f"Training failed: {exc}",
        )
    train_seconds = time.perf_counter() - train_start

    predict_start = time.perf_counter()
    predictions = model.predict(X_test)
    inference_seconds = time.perf_counter() - predict_start
    predictions = _inverse_transform_target(np.asarray(predictions), target_mode)
    predictions = np.clip(predictions, a_min=0.0, a_max=None)

    try:
        model_size_bytes = len(pickle.dumps(model))
    except Exception:
        model_size_bytes = None

    return ModelRunResult(
        model_name=model_name,
        target_mode=target_mode,
        fitted_model=model,
        predictions=predictions,
        train_seconds=train_seconds,
        inference_seconds=inference_seconds,
        model_size_bytes=model_size_bytes,
    )
