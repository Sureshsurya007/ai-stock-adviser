"""PyTorch Multi-Layer LSTM Stock Price Forecaster with evaluation and persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from config import (
    EARLY_STOPPING_PATIENCE,
    LOOKBACK_WINDOW,
    LSTM_BATCH_SIZE,
    LSTM_DROPOUT,
    LSTM_EPOCHS,
    LSTM_HIDDEN_SIZE,
    LSTM_LEARNING_RATE,
    LSTM_NUM_LAYERS,
    MODELS_DIR,
    RANDOM_SEED,
    TRAIN_SPLIT_RATIO,
)
from src.data_loader import add_technical_indicators

FEATURE_COLUMNS = [
    "Close",
    "Volume",
    "SMA_20",
    "SMA_50",
    "EMA_12",
    "RSI_14",
    "MACD",
    "Volatility_20",
]


def _set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class StockLSTM(nn.Module):
    """Multi-layer LSTM network with dropout and dense regression head."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = LSTM_HIDDEN_SIZE,
        num_layers: int = LSTM_NUM_LAYERS,
        dropout: float = LSTM_DROPOUT,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


@dataclass
class LSTMForecastResult:
    ticker: str
    metrics: dict[str, float]
    test_dates: list[str]
    y_test_actual: list[float]
    y_test_pred: list[float]
    future_dates: list[str]
    future_pred: list[float]
    future_lower: list[float]
    future_upper: list[float]
    train_losses: list[float]
    val_losses: list[float]
    last_close: float
    predicted_next_close: float
    expected_return_pct: float
    loaded_from_cache: bool = False


def create_sequences(
    features_scaled: np.ndarray,
    target_scaled: np.ndarray,
    lookback: int = LOOKBACK_WINDOW,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding-window (X, y) sequences without future leakage."""
    x_seq, y_seq = [], []
    for i in range(lookback, len(features_scaled)):
        x_seq.append(features_scaled[i - lookback : i])
        y_seq.append(target_scaled[i])
    return np.asarray(x_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prev_actual: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute MAPE (%), RMSE, MAE, and Directional Accuracy (%)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    safe_denom = np.where(np.abs(y_true) < 1e-8, 1e-8, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / safe_denom)) * 100.0)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    if prev_actual is not None and len(prev_actual) == len(y_true):
        true_dir = np.sign(y_true - prev_actual)
        pred_dir = np.sign(y_pred - prev_actual)
        dir_acc = float(np.mean(true_dir == pred_dir) * 100.0)
    elif len(y_true) > 1:
        true_dir = np.sign(np.diff(y_true))
        pred_dir = np.sign(np.diff(y_pred))
        dir_acc = float(np.mean(true_dir == pred_dir) * 100.0)
    else:
        dir_acc = 0.0

    return {
        "mape": round(mape, 2),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "directional_accuracy": round(dir_acc, 2),
    }


def _model_checkpoint_path(ticker: str) -> Path:
    safe = ticker.replace(".", "_").replace("^", "_")
    return MODELS_DIR / f"{safe}_lstm.pt"


def _forecast_future_steps(
    model: StockLSTM,
    df_history: pd.DataFrame,
    feature_scaler: MinMaxScaler,
    target_scaler: MinMaxScaler,
    horizon_days: int,
    lookback: int,
    residual_std: float,
    device: torch.device,
) -> tuple[list[str], list[float], list[float], list[float]]:
    """Iteratively roll out `horizon_days` business-day forecasts with 95% confidence bands."""
    model.eval()
    work_df = df_history[["Open", "High", "Low", "Close", "Volume"]].copy()
    avg_vol = float(work_df["Volume"].tail(20).mean())

    future_dates: list[str] = []
    future_pred: list[float] = []
    future_lower: list[float] = []
    future_upper: list[float] = []

    last_date = pd.Timestamp(work_df.index[-1])
    next_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days)

    with torch.no_grad():
        for step_idx, next_dt in enumerate(next_dates, start=1):
            enriched = add_technical_indicators(work_df)
            window = enriched[FEATURE_COLUMNS].tail(lookback).values
            window_scaled = feature_scaler.transform(window)
            x_tensor = torch.tensor(window_scaled, dtype=torch.float32, device=device).unsqueeze(0)

            pred_scaled = model(x_tensor).cpu().numpy().reshape(-1, 1)
            pred_price = float(target_scaler.inverse_transform(pred_scaled)[0, 0])
            pred_price = max(pred_price, 0.01)

            band = 1.96 * residual_std * np.sqrt(step_idx)
            future_dates.append(next_dt.strftime("%Y-%m-%d"))
            future_pred.append(round(pred_price, 2))
            future_lower.append(round(max(pred_price - band, 0.01), 2))
            future_upper.append(round(pred_price + band, 2))

            new_row = pd.DataFrame(
                {
                    "Open": [pred_price],
                    "High": [pred_price],
                    "Low": [pred_price],
                    "Close": [pred_price],
                    "Volume": [avg_vol],
                },
                index=[next_dt],
            )
            work_df = pd.concat([work_df, new_row])

    return future_dates, future_pred, future_lower, future_upper


def train_and_forecast(
    ticker: str,
    df: pd.DataFrame,
    horizon_days: int = 7,
    lookback: int = LOOKBACK_WINDOW,
    epochs: int = LSTM_EPOCHS,
    force_retrain: bool = False,
) -> LSTMForecastResult:
    """Train (or load cached) LSTM on 5y OHLCV+technicals and forecast `horizon_days` ahead."""
    _set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clean_df = df.dropna(subset=FEATURE_COLUMNS).copy()
    if len(clean_df) < lookback + 40:
        raise ValueError(
            f"Not enough historical rows ({len(clean_df)}) for lookback={lookback}."
        )

    split_idx = int(len(clean_df) * TRAIN_SPLIT_RATIO)
    feature_values = clean_df[FEATURE_COLUMNS].values
    target_values = clean_df[["Close"]].values

    ckpt_path = _model_checkpoint_path(ticker)
    loaded_from_cache = False

    if ckpt_path.exists() and not force_retrain:
        ckpt: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("lookback") == lookback and ckpt.get("n_features") == len(FEATURE_COLUMNS):
            feature_scaler: MinMaxScaler = ckpt["feature_scaler"]
            target_scaler: MinMaxScaler = ckpt["target_scaler"]
            model = StockLSTM(input_size=len(FEATURE_COLUMNS)).to(device)
            model.load_state_dict(ckpt["model_state"])
            train_losses = ckpt.get("train_losses", [])
            val_losses = ckpt.get("val_losses", [])
            loaded_from_cache = True

    if not loaded_from_cache:
        feature_scaler = MinMaxScaler(feature_range=(0, 1))
        target_scaler = MinMaxScaler(feature_range=(0, 1))

        feature_scaler.fit(feature_values[:split_idx])
        target_scaler.fit(target_values[:split_idx])

        features_scaled = feature_scaler.transform(feature_values)
        target_scaled = target_scaler.transform(target_values).ravel()

        x_all, y_all = create_sequences(features_scaled, target_scaled, lookback=lookback)
        seq_split = max(1, split_idx - lookback)

        x_train, y_train = x_all[:seq_split], y_all[:seq_split]
        x_val, y_val = x_all[seq_split:], y_all[seq_split:]

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
            batch_size=LSTM_BATCH_SIZE,
            shuffle=True,
        )

        model = StockLSTM(input_size=len(FEATURE_COLUMNS)).to(device)
        criterion = nn.HuberLoss(delta=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LSTM_LEARNING_RATE, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )

        best_val_loss = float("inf")
        best_state: dict[str, Any] | None = None
        patience_counter = 0
        train_losses = []
        val_losses = []

        x_val_t = torch.from_numpy(x_val).to(device)
        y_val_t = torch.from_numpy(y_val).to(device)

        for _ in range(epochs):
            model.train()
            batch_losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                preds = model(xb)
                loss = criterion(preds, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                batch_losses.append(float(loss.item()))

            train_loss = float(np.mean(batch_losses))
            model.eval()
            with torch.no_grad():
                val_preds = model(x_val_t)
                val_loss = float(criterion(val_preds, y_val_t).item())

            train_losses.append(round(train_loss, 6))
            val_losses.append(round(val_loss, 6))
            scheduler.step(val_loss)

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= EARLY_STOPPING_PATIENCE:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        torch.save(
            {
                "model_state": model.state_dict(),
                "feature_scaler": feature_scaler,
                "target_scaler": target_scaler,
                "lookback": lookback,
                "n_features": len(FEATURE_COLUMNS),
                "train_losses": train_losses,
                "val_losses": val_losses,
            },
            ckpt_path,
        )

    # Evaluate on held-out test set
    features_scaled = feature_scaler.transform(feature_values)
    target_scaled = target_scaler.transform(target_values).ravel()
    x_all, y_all = create_sequences(features_scaled, target_scaled, lookback=lookback)
    seq_split = max(1, split_idx - lookback)
    x_test = x_all[seq_split:]
    y_test_scaled = y_all[seq_split:]

    model.eval()
    with torch.no_grad():
        test_preds_scaled = (
            model(torch.from_numpy(x_test).to(device)).cpu().numpy().reshape(-1, 1)
        )

    y_test_pred = target_scaler.inverse_transform(test_preds_scaled).ravel()
    y_test_actual = target_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).ravel()

    test_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in clean_df.index[lookback + seq_split :]]
    prev_actual = clean_df["Close"].values[lookback + seq_split - 1 : -1]
    metrics = compute_metrics(y_test_actual, y_test_pred, prev_actual=prev_actual)

    residual_std = float(np.std(y_test_actual - y_test_pred))
    future_dates, future_pred, future_lower, future_upper = _forecast_future_steps(
        model=model,
        df_history=clean_df,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        horizon_days=horizon_days,
        lookback=lookback,
        residual_std=residual_std,
        device=device,
    )

    last_close = float(clean_df["Close"].iloc[-1])
    predicted_next_close = float(future_pred[-1]) if future_pred else last_close
    expected_return_pct = ((predicted_next_close - last_close) / last_close * 100.0) if last_close else 0.0

    return LSTMForecastResult(
        ticker=ticker,
        metrics=metrics,
        test_dates=test_dates,
        y_test_actual=[round(float(x), 2) for x in y_test_actual],
        y_test_pred=[round(float(x), 2) for x in y_test_pred],
        future_dates=future_dates,
        future_pred=future_pred,
        future_lower=future_lower,
        future_upper=future_upper,
        train_losses=train_losses,
        val_losses=val_losses,
        last_close=round(last_close, 2),
        predicted_next_close=round(predicted_next_close, 2),
        expected_return_pct=round(expected_return_pct, 2),
        loaded_from_cache=loaded_from_cache,
    )
