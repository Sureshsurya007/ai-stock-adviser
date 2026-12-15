"""Central configuration for the AI-Powered Intelligent Stock Adviser."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Popular NSE and BSE stocks (company display name -> ticker)
NSE_TICKERS: dict[str, str] = {
    "Reliance Industries": "RELIANCE.NS",
    "Tata Consultancy Services (TCS)": "TCS.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "State Bank of India (SBI)": "SBIN.NS",
    "Bharti Airtel": "BHARTIARTL.NS",
    "ITC Limited": "ITC.NS",
    "Larsen & Toubro (L&T)": "LT.NS",
    "Wipro": "WIPRO.NS",
    "Hindustan Unilever": "HINDUNILVR.NS",
    "Axis Bank": "AXISBANK.NS",
    "Kotak Mahindra Bank": "KOTAKBANK.NS",
    "Tata Motors": "TATAMOTORS.NS",
    "Sun Pharma": "SUNPHARMA.NS",
}

BSE_TICKERS: dict[str, str] = {
    "Reliance Industries (BSE)": "RELIANCE.BO",
    "TCS (BSE)": "TCS.BO",
    "Infosys (BSE)": "INFY.BO",
    "HDFC Bank (BSE)": "HDFCBANK.BO",
    "ICICI Bank (BSE)": "ICICIBANK.BO",
    "State Bank of India (BSE)": "SBIN.BO",
    "ITC Limited (BSE)": "ITC.BO",
    "Larsen & Toubro (BSE)": "LT.BO",
}

# Data & Model Defaults
HISTORY_YEARS = 5
LOOKBACK_WINDOW = 60
TRAIN_SPLIT_RATIO = 0.80
DEFAULT_FORECAST_DAYS = 7

# LSTM Hyperparameters
LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.2
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 32
LSTM_LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 8
RANDOM_SEED = 42

# Signal Weights (must sum to 1.0)
SIGNAL_WEIGHTS = {
    "lstm": 0.50,
    "sentiment": 0.25,
    "technical": 0.25,
}
