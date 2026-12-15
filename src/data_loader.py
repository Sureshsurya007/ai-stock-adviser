"""NSE/BSE historical & live market data loader and technical indicator engine."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from config import DATA_DIR, HISTORY_YEARS

CACHE_TTL_HOURS = 6


def normalize_ticker(ticker: str, exchange: str = "NSE") -> str:
    """Normalize an Indian stock symbol to include .NS (NSE) or .BO (BSE) suffix."""
    cleaned = ticker.strip().upper()
    if not cleaned:
        raise ValueError("Ticker symbol cannot be empty.")
    if cleaned.endswith(".NS") or cleaned.endswith(".BO"):
        return cleaned
    suffix = ".BO" if exchange.upper() == "BSE" else ".NS"
    return f"{cleaned}{suffix}"


def _cache_path(ticker: str, years: int) -> Path:
    safe_name = ticker.replace(".", "_").replace("^", "_")
    return DATA_DIR / f"{safe_name}_{years}y.csv"


def _is_cache_fresh(path: Path, ttl_hours: int = CACHE_TTL_HOURS) -> bool:
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return datetime.now() - mtime < timedelta(hours=ttl_hours)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators (SMA, EMA, MACD, RSI-14, Bollinger Bands, Volatility)."""
    data = df.copy()
    close = data["Close"].astype(float)

    data["SMA_20"] = close.rolling(window=20, min_periods=1).mean()
    data["SMA_50"] = close.rolling(window=50, min_periods=1).mean()
    data["SMA_200"] = close.rolling(window=200, min_periods=1).mean()

    data["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    data["EMA_26"] = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = data["EMA_12"] - data["EMA_26"]
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACD_Hist"] = data["MACD"] - data["MACD_Signal"]

    # Wilder-style RSI-14
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    data["RSI_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # Bollinger Bands (20-day, 2 std)
    std_20 = close.rolling(window=20, min_periods=1).std().fillna(0.0)
    data["BB_Middle"] = data["SMA_20"]
    data["BB_Upper"] = data["BB_Middle"] + 2.0 * std_20
    data["BB_Lower"] = data["BB_Middle"] - 2.0 * std_20

    data["Daily_Return"] = close.pct_change().fillna(0.0)
    data["Volatility_20"] = data["Daily_Return"].rolling(window=20, min_periods=1).std().fillna(0.0)

    return data


def fetch_historical_data(
    ticker: str,
    years: int = HISTORY_YEARS,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch `years` of daily OHLCV data for an NSE/BSE ticker and enrich with technicals."""
    cache_file = _cache_path(ticker, years)
    df: pd.DataFrame | None = None

    if use_cache and _is_cache_fresh(cache_file):
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)

    if df is None or df.empty:
        yf_ticker = yf.Ticker(ticker)
        df = yf_ticker.history(period=f"{years}y", interval="1d", auto_adjust=True)
        if df.empty:
            raise ValueError(f"No historical data returned for ticker '{ticker}'.")
        # Normalize timezone-aware index to naive dates for clean plotting/CSV roundtrip
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        if use_cache:
            df.to_csv(cache_file)

    return add_technical_indicators(df)


def fetch_intraday_data(ticker: str, period: str = "1d", interval: str = "5m") -> pd.DataFrame:
    """Fetch intraday price ticks for live price tracking."""
    df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
    if df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])


def fetch_live_quote(ticker: str) -> dict[str, Any]:
    """Fetch live/latest quote metadata for an NSE/BSE ticker."""
    yf_ticker = yf.Ticker(ticker)
    fast = getattr(yf_ticker, "fast_info", None)

    price = None
    prev_close = None
    day_high = None
    day_low = None
    year_high = None
    year_low = None
    volume = None
    market_cap = None
    currency = "INR"

    if fast is not None:
        price = getattr(fast, "last_price", None)
        prev_close = getattr(fast, "previous_close", None)
        day_high = getattr(fast, "day_high", None)
        day_low = getattr(fast, "day_low", None)
        year_high = getattr(fast, "year_high", None)
        year_low = getattr(fast, "year_low", None)
        volume = getattr(fast, "last_volume", None)
        market_cap = getattr(fast, "market_cap", None)
        currency = getattr(fast, "currency", None) or "INR"

    info: dict[str, Any] = {}
    try:
        info = yf_ticker.info or {}
    except Exception:
        info = {}

    if price is None:
        hist = yf_ticker.history(period="5d", interval="1d")
        if not hist.empty:
            price = float(hist["Close"].iloc[-1])
            if len(hist) >= 2 and prev_close is None:
                prev_close = float(hist["Close"].iloc[-2])

    price = float(price) if price is not None else 0.0
    prev_close = float(prev_close) if prev_close is not None else price
    change = price - prev_close
    change_pct = (change / prev_close * 100.0) if prev_close else 0.0

    return {
        "ticker": ticker,
        "company_name": info.get("shortName") or info.get("longName") or ticker,
        "sector": info.get("sector") or "Indian Equities",
        "price": price,
        "prev_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "day_high": float(day_high) if day_high is not None else price,
        "day_low": float(day_low) if day_low is not None else price,
        "year_high": float(year_high) if year_high is not None else price,
        "year_low": float(year_low) if year_low is not None else price,
        "volume": int(volume) if volume is not None else 0,
        "market_cap": float(market_cap) if market_cap is not None else None,
        "pe_ratio": info.get("trailingPE"),
        "currency": currency,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
