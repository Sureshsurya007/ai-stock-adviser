"""CLI benchmark script to train and evaluate the 5-year NSE/BSE LSTM model."""

from __future__ import annotations

import argparse

from config import HISTORY_YEARS, LSTM_EPOCHS
from src.data_loader import fetch_historical_data, normalize_ticker
from src.lstm_model import train_and_forecast


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 5-year NSE/BSE LSTM forecaster")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"],
        help="List of NSE/BSE tickers to benchmark",
    )
    parser.add_argument("--epochs", type=int, default=LSTM_EPOCHS)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    print(f"{'Ticker':<15} {'Rows':>6} {'MAPE (%)':>10} {'RMSE (INR)':>12} {'Dir Acc (%)':>13}")
    print("-" * 62)

    mapes = []
    for raw in args.tickers:
        ticker = normalize_ticker(raw)
        df = fetch_historical_data(ticker, years=HISTORY_YEARS, use_cache=True)
        res = train_and_forecast(
            ticker=ticker,
            df=df,
            horizon_days=7,
            epochs=args.epochs,
            force_retrain=args.retrain,
        )
        m = res.metrics
        mapes.append(m["mape"])
        print(
            f"{ticker:<15} {len(df):>6} {m['mape']:>10.2f} {m['rmse']:>12.2f} {m['directional_accuracy']:>13.2f}"
        )

    if mapes:
        print("-" * 62)
        print(f"Average Test MAPE across {len(mapes)} tickers: {sum(mapes) / len(mapes):.2f}%")


if __name__ == "__main__":
    main()
