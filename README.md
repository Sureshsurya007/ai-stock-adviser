# AI-Powered Intelligent Stock Adviser

An end-to-end Indian equities (NSE/BSE) forecasting and advisory platform powered by a **2-Layer PyTorch LSTM** trained on 5 years of historical OHLCV + technical indicators, **live price tracking**, and **financial news-sentiment-based Buy/Sell signals** in an interactive **Streamlit** dashboard.

## Features

- **5-Year NSE/BSE Historical Data & Technicals**: Fetches 5 years of daily market data via `yfinance` for any `.NS` / `.BO` ticker, computing SMA (20/50/200), EMA (12/26), MACD, RSI-14, Bollinger Bands, and 20-day Volatility.
- **PyTorch LSTM Price Forecaster**: Multi-layer LSTM with Huber loss, AdamW, LR scheduling, early stopping, leak-free train/test scaling, 95% confidence bands, and per-ticker checkpoint caching.
- **Live Price Tracking**: Real-time quote KPIs, 5-minute intraday price chart, and optional 30-second auto-refresh.
- **News Sentiment Analysis**: Fetches live headlines from Yahoo Finance & Google News RSS and scores them using a financial-lexicon-enhanced VADER analyzer.
- **Hybrid Buy/Sell Advisory Engine**: Fuses LSTM expected return (50%), news sentiment (25%), and technical indicators (25%) into `STRONG BUY / BUY / HOLD / SELL / STRONG SELL` signals with confidence scores and clear rationale.

## Project Structure

```
ai-stock-adviser/
├── app.py                  # Streamlit interactive dashboard
├── config.py               # NSE/BSE tickers, hyperparameters, signal weights
├── train_benchmark.py      # CLI script to benchmark 5Y LSTM MAPE across tickers
├── requirements.txt        # Python dependencies
├── src/
│   ├── data_loader.py      # 5Y OHLCV, intraday ticks, live quotes, technicals
│   ├── lstm_model.py       # PyTorch LSTM model, training, evaluation & rollout
│   ├── sentiment.py        # Live news fetcher & financial VADER sentiment
│   └── signals.py          # Hybrid Buy/Hold/Sell advisory signal engine
└── tests/
    └── test_pipeline.py    # Unit & integration tests
```

## Quick Start

```bash
# 1. Activate the virtual environment
.venv\Scripts\activate

# 2. Run the Streamlit dashboard
streamlit run app.py

# 3. (Optional) Run the 5-year NSE/BSE MAPE benchmark
python train_benchmark.py --tickers RELIANCE.NS TCS.NS HDFCBANK.NS INFY.NS

# 4. Run tests
pytest -v
```
