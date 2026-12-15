"""Automated unit and integration tests for the AI-Powered Intelligent Stock Adviser."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import add_technical_indicators, normalize_ticker
from src.lstm_model import compute_metrics, create_sequences, train_and_forecast
from src.sentiment import analyze_headlines
from src.signals import generate_advisory_signal


def _make_synthetic_ohlcv(rows: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end="2026-12-01", periods=rows)
    returns = rng.normal(loc=0.0005, scale=0.012, size=rows)
    close = 2500.0 * np.cumprod(1.0 + returns)
    df = pd.DataFrame(
        {
            "Open": close * (1.0 - rng.uniform(0, 0.005, rows)),
            "High": close * (1.0 + rng.uniform(0, 0.01, rows)),
            "Low": close * (1.0 - rng.uniform(0, 0.01, rows)),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, size=rows),
        },
        index=dates,
    )
    return add_technical_indicators(df)


def test_normalize_ticker() -> None:
    assert normalize_ticker("reliance", "NSE") == "RELIANCE.NS"
    assert normalize_ticker("tcs", "BSE") == "TCS.BO"
    assert normalize_ticker("INFY.NS", "BSE") == "INFY.NS"
    with pytest.raises(ValueError):
        normalize_ticker("   ")


def test_technical_indicators_columns() -> None:
    df = _make_synthetic_ohlcv(120)
    for col in ["SMA_20", "SMA_50", "EMA_12", "MACD", "MACD_Signal", "RSI_14", "BB_Upper", "Volatility_20"]:
        assert col in df.columns
        assert not df[col].isna().any()
    assert ((df["RSI_14"] >= 0) & (df["RSI_14"] <= 100)).all()


def test_sequence_creation_and_metrics() -> None:
    feats = np.arange(100 * 4, dtype=np.float32).reshape(100, 4)
    target = np.arange(100, dtype=np.float32)
    x_seq, y_seq = create_sequences(feats, target, lookback=10)
    assert x_seq.shape == (90, 10, 4)
    assert y_seq.shape == (90,)
    assert y_seq[0] == 10.0

    m = compute_metrics(np.array([100.0, 200.0]), np.array([104.0, 192.0]))
    assert m["mape"] == 4.0
    assert m["mae"] == 6.0


def test_lstm_train_and_forecast_pipeline(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("src.lstm_model.MODELS_DIR", tmp_path)
    df = _make_synthetic_ohlcv(260)
    result = train_and_forecast(
        ticker="TEST.NS",
        df=df,
        horizon_days=5,
        lookback=30,
        epochs=5,
        force_retrain=True,
    )
    assert len(result.future_dates) == 5
    assert len(result.future_pred) == 5
    assert result.metrics["mape"] >= 0.0
    assert all(lo <= pr <= hi for lo, pr, hi in zip(result.future_lower, result.future_pred, result.future_upper))


def test_sentiment_and_signal_generation() -> None:
    articles = [
        {"title": "Reliance Industries profit surges 18% on strong retail rally", "publisher": "ET"},
        {"title": "Brokerage upgrades stock with bullish breakout target", "publisher": "Mint"},
    ]
    summary = analyze_headlines(articles)
    assert summary.label == "Bullish"
    assert summary.overall_score > 0.2
    assert summary.positive_count == 2

    df = _make_synthetic_ohlcv(100)
    signal = generate_advisory_signal(
        expected_return_pct=4.5,
        sentiment_score=summary.overall_score,
        sentiment_label=summary.label,
        latest_row=df.iloc[-1],
        mape=3.8,
    )
    assert signal.action in {"BUY", "STRONG BUY"}
    assert 25.0 <= signal.confidence <= 96.0
    assert len(signal.reasons) >= 3
