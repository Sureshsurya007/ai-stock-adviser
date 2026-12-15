"""Hybrid AI Buy/Sell Advisory Signal Engine combining LSTM, News Sentiment & Technicals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import SIGNAL_WEIGHTS


@dataclass
class AdvisorySignal:
    action: str
    composite_score: float
    confidence: float
    lstm_score: float
    sentiment_score: float
    technical_score: float
    reasons: list[str]


def _compute_technical_score(latest: pd.Series) -> tuple[float, list[str]]:
    """Compute a normalized [-1, +1] technical score from RSI, MACD, and Moving Averages."""
    reasons: list[str] = []
    sub_scores: list[float] = []

    rsi = float(latest.get("RSI_14", 50.0))
    if rsi < 30:
        sub_scores.append(0.8)
        reasons.append(f"RSI-14 is oversold ({rsi:.1f}), suggesting potential upside reversal.")
    elif rsi > 70:
        sub_scores.append(-0.8)
        reasons.append(f"RSI-14 is overbought ({rsi:.1f}), indicating pullback risk.")
    else:
        # Mildly bullish between 50-65, mildly bearish 35-50
        sub_scores.append(float(np.clip((50.0 - rsi) / 50.0, -0.4, 0.4)))
        reasons.append(f"RSI-14 is in neutral territory ({rsi:.1f}).")

    macd = float(latest.get("MACD", 0.0))
    macd_sig = float(latest.get("MACD_Signal", 0.0))
    if macd > macd_sig:
        sub_scores.append(0.6)
        reasons.append(f"MACD ({macd:.2f}) is above Signal ({macd_sig:.2f}) — bullish momentum.")
    elif macd < macd_sig:
        sub_scores.append(-0.6)
        reasons.append(f"MACD ({macd:.2f}) is below Signal ({macd_sig:.2f}) — bearish momentum.")
    else:
        sub_scores.append(0.0)

    close = float(latest.get("Close", 0.0))
    sma_20 = float(latest.get("SMA_20", close))
    sma_50 = float(latest.get("SMA_50", close))
    if close > sma_20 > sma_50:
        sub_scores.append(0.7)
        reasons.append("Price is trading above both SMA-20 and SMA-50 (uptrend).")
    elif close < sma_20 < sma_50:
        sub_scores.append(-0.7)
        reasons.append("Price is trading below both SMA-20 and SMA-50 (downtrend).")
    else:
        sub_scores.append(0.0)
        reasons.append("Moving averages (SMA-20 / SMA-50) show mixed/sideways trend.")

    tech_score = float(np.clip(np.mean(sub_scores), -1.0, 1.0))
    return round(tech_score, 3), reasons


def generate_advisory_signal(
    expected_return_pct: float,
    sentiment_score: float,
    sentiment_label: str,
    latest_row: pd.Series,
    mape: float,
) -> AdvisorySignal:
    """Fuse LSTM forecast return, news sentiment, and technicals into a Buy/Hold/Sell signal."""
    # Map expected return [-6%, +6%] -> [-1, +1]
    lstm_score = float(np.clip(expected_return_pct / 6.0, -1.0, 1.0))
    sent_score = float(np.clip(sentiment_score, -1.0, 1.0))
    tech_score, tech_reasons = _compute_technical_score(latest_row)

    composite = (
        SIGNAL_WEIGHTS["lstm"] * lstm_score
        + SIGNAL_WEIGHTS["sentiment"] * sent_score
        + SIGNAL_WEIGHTS["technical"] * tech_score
    )
    composite = round(float(np.clip(composite, -1.0, 1.0)), 3)

    if composite >= 0.40:
        action = "STRONG BUY"
    elif composite >= 0.12:
        action = "BUY"
    elif composite <= -0.40:
        action = "STRONG SELL"
    elif composite <= -0.12:
        action = "SELL"
    else:
        action = "HOLD"

    # Confidence blends signal strength + model accuracy (lower MAPE -> higher confidence)
    signal_strength = abs(composite)
    accuracy_factor = float(np.clip(1.0 - (mape / 20.0), 0.35, 1.0))
    confidence = round(float(np.clip((0.45 + 0.55 * signal_strength) * accuracy_factor * 100.0, 25.0, 96.0)), 1)

    reasons = [
        f"LSTM 5-year model forecasts {expected_return_pct:+.2f}% move (test MAPE: {mape:.2f}%).",
        f"News sentiment is {sentiment_label} (compound score: {sent_score:+.3f}).",
        *tech_reasons,
    ]

    return AdvisorySignal(
        action=action,
        composite_score=composite,
        confidence=confidence,
        lstm_score=round(lstm_score, 3),
        sentiment_score=round(sent_score, 3),
        technical_score=tech_score,
        reasons=reasons,
    )
