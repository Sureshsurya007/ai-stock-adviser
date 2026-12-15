"""Streamlit Dashboard for the AI-Powered Intelligent Stock Adviser."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import (
    BSE_TICKERS,
    DEFAULT_FORECAST_DAYS,
    HISTORY_YEARS,
    LSTM_EPOCHS,
    NSE_TICKERS,
)
from src.data_loader import (
    fetch_historical_data,
    fetch_intraday_data,
    fetch_live_quote,
    normalize_ticker,
)
from src.lstm_model import train_and_forecast
from src.sentiment import fetch_and_analyze_news
from src.signals import generate_advisory_signal

st.set_page_config(
    page_title="AI-Powered Intelligent Stock Adviser",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .signal-badge {
        padding: 10px 18px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.15rem;
        text-align: center;
        letter-spacing: 0.5px;
    }
    .signal-buy { background: rgba(16, 185, 129, 0.18); color: #10b981; border: 1px solid #10b981; }
    .signal-sell { background: rgba(239, 68, 68, 0.18); color: #ef4444; border: 1px solid #ef4444; }
    .signal-hold { background: rgba(245, 158, 11, 0.18); color: #f59e0b; border: 1px solid #f59e0b; }
    .news-card {
        padding: 12px 16px;
        border-radius: 8px;
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin-bottom: 10px;
        background: rgba(15, 23, 42, 0.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_inr_cap(val: float | None) -> str:
    if not val:
        return "N/A"
    if val >= 1e12:
        return f"₹{val / 1e12:.2f}T"
    if val >= 1e9:
        return f"₹{val / 1e9:.2f}B"
    return f"₹{val / 1e7:.2f}Cr"


def _signal_css_class(action: str) -> str:
    if "BUY" in action:
        return "signal-buy"
    if "SELL" in action:
        return "signal-sell"
    return "signal-hold"


@st.cache_data(ttl=300, show_spinner=False)
def load_market_history(ticker: str, years: int) -> pd.DataFrame:
    return fetch_historical_data(ticker, years=years, use_cache=True)


@st.cache_data(ttl=300, show_spinner=False)
def load_news_sentiment(ticker: str, company_name: str):
    return fetch_and_analyze_news(ticker, company_name)


# --- Sidebar Controls ---
with st.sidebar:
    st.title("📈 AI Stock Adviser")
    st.caption("5-Year NSE/BSE LSTM Forecasting + Live Price & News Sentiment")

    exchange = st.radio("Exchange", ["NSE", "BSE"], horizontal=True)
    ticker_map = NSE_TICKERS if exchange == "NSE" else BSE_TICKERS
    selected_name = st.selectbox("Select Stock", list(ticker_map.keys()))
    custom_symbol = st.text_input(
        "Or enter custom ticker",
        placeholder="e.g., ZOMATO.NS or TATAPOWER.BO",
    )

    raw_ticker = custom_symbol.strip() if custom_symbol.strip() else ticker_map[selected_name]
    ticker = normalize_ticker(raw_ticker, exchange=exchange)

    st.divider()
    horizon_days = st.slider("Forecast Horizon (Trading Days)", 1, 30, DEFAULT_FORECAST_DAYS)
    epochs = st.slider("LSTM Training Epochs", 20, 80, LSTM_EPOCHS, step=5)
    auto_refresh = st.toggle("Live Price Auto-Refresh (30s)", value=False)

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        refresh_clicked = st.button("🔄 Refresh Data", use_container_width=True)
    with col_btn2:
        retrain_clicked = st.button("🧠 Retrain LSTM", type="primary", use_container_width=True)

    if refresh_clicked:
        load_market_history.clear()
        load_news_sentiment.clear()

    st.divider()
    st.caption(
        "⚠️ **Disclaimer**: For educational & research purposes only. "
        "Not SEBI-registered financial advice."
    )


# --- Load Data, Model & Sentiment ---
try:
    with st.spinner(f"Fetching 5-year market data & live quote for {ticker}..."):
        df_hist = load_market_history(ticker, HISTORY_YEARS)
        quote = fetch_live_quote(ticker)
except Exception as exc:
    st.error(f"Could not fetch market data for **{ticker}**: {exc}")
    st.stop()

with st.spinner(f"Running LSTM forecast model for {ticker}..."):
    forecast = train_and_forecast(
        ticker=ticker,
        df=df_hist,
        horizon_days=horizon_days,
        epochs=epochs,
        force_retrain=retrain_clicked,
    )

with st.spinner(f"Analyzing live financial news sentiment for {quote['company_name']}..."):
    sentiment = load_news_sentiment(ticker, quote["company_name"])

latest_row = df_hist.iloc[-1]
signal = generate_advisory_signal(
    expected_return_pct=forecast.expected_return_pct,
    sentiment_score=sentiment.overall_score,
    sentiment_label=sentiment.label,
    latest_row=latest_row,
    mape=forecast.metrics["mape"],
)

# --- Top Header & Signal Banner ---
head_left, head_right = st.columns([3, 1])
with head_left:
    st.subheader(f"{quote['company_name']} ({ticker})")
    st.caption(
        f"Sector: **{quote['sector']}** | 5-Year History: **{len(df_hist)} trading days** | "
        f"Model: {'Cached Checkpoint' if forecast.loaded_from_cache else 'Freshly Trained'} | "
        f"Updated: {quote['timestamp']}"
    )
with head_right:
    css_cls = _signal_css_class(signal.action)
    st.markdown(
        f'<div class="signal-badge {css_cls}">{signal.action}<br>'
        f'<span style="font-size:0.85rem;font-weight:500;">Confidence: {signal.confidence:.1f}%</span></div>',
        unsafe_allow_html=True,
    )

# --- Live Price KPI Fragment ---
@st.fragment(run_every=30 if auto_refresh else None)
def render_kpi_strip() -> None:
    live = fetch_live_quote(ticker) if auto_refresh else quote
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Live Price",
        f"₹{live['price']:,.2f}",
        f"{live['change']:+.2f} ({live['change_pct']:+.2f}%)",
    )
    k2.metric(
        f"LSTM Target ({horizon_days}D)",
        f"₹{forecast.predicted_next_close:,.2f}",
        f"{forecast.expected_return_pct:+.2f}%",
    )
    k3.metric(
        "5Y LSTM Test MAPE",
        f"{forecast.metrics['mape']:.2f}%",
        f"Dir Acc: {forecast.metrics['directional_accuracy']:.1f}%",
    )
    k4.metric(
        "News Sentiment",
        sentiment.label,
        f"Score: {sentiment.overall_score:+.3f} ({len(sentiment.articles)} articles)",
    )
    k5.metric(
        "RSI-14",
        f"{float(latest_row['RSI_14']):.1f}",
        "Oversold" if latest_row["RSI_14"] < 30 else ("Overbought" if latest_row["RSI_14"] > 70 else "Neutral"),
    )


render_kpi_strip()

# --- Main Tabs ---
tab_forecast, tab_news, tab_technicals, tab_eval = st.tabs(
    [
        "📊 Price & LSTM Forecast",
        "📰 News & Sentiment",
        "⚙️ Technicals & Signal Logic",
        "🧪 Model Evaluation (5Y)",
    ]
)

with tab_forecast:
    # Live Intraday & Fundamentals
    intraday_df = fetch_intraday_data(ticker)
    c_intra, c_fund = st.columns([2, 1])
    with c_intra:
        st.markdown("#### Live Intraday Price Tracker (5m)")
        if not intraday_df.empty:
            fig_intra = go.Figure()
            fig_intra.add_trace(
                go.Scatter(
                    x=intraday_df.index,
                    y=intraday_df["Close"],
                    mode="lines",
                    name="Intraday Close",
                    line=dict(color="#38bdf8", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.12)",
                )
            )
            fig_intra.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=10, b=10),
                template="plotly_dark",
                yaxis_title="Price (₹)",
            )
            st.plotly_chart(fig_intra, use_container_width=True)
        else:
            st.info("Intraday 5m ticks are unavailable right now (market may be closed).")

    with c_fund:
        st.markdown("#### Market Snapshot")
        st.write(f"**Day Range:** ₹{quote['day_low']:,.2f} – ₹{quote['day_high']:,.2f}")
        st.write(f"**52W Range:** ₹{quote['year_low']:,.2f} – ₹{quote['year_high']:,.2f}")
        st.write(f"**Volume:** {quote['volume']:,}")
        st.write(f"**Market Cap:** {_format_inr_cap(quote['market_cap'])}")
        pe = quote.get("pe_ratio")
        st.write(f"**Trailing P/E:** {pe:.2f}" if pe else "**Trailing P/E:** N/A")

    st.markdown("#### Historical Price & Multi-Day LSTM Forecast")
    recent_df = df_hist.tail(180)
    fig_main = go.Figure()
    fig_main.add_trace(
        go.Candlestick(
            x=recent_df.index,
            open=recent_df["Open"],
            high=recent_df["High"],
            low=recent_df["Low"],
            close=recent_df["Close"],
            name="OHLC",
        )
    )
    fig_main.add_trace(
        go.Scatter(
            x=recent_df.index,
            y=recent_df["SMA_20"],
            name="SMA 20",
            line=dict(color="#f59e0b", width=1.4),
        )
    )
    fig_main.add_trace(
        go.Scatter(
            x=recent_df.index,
            y=recent_df["SMA_50"],
            name="SMA 50",
            line=dict(color="#a855f7", width=1.4),
        )
    )

    # Connect last historical close to forecast
    bridge_dates = [recent_df.index[-1].strftime("%Y-%m-%d")] + forecast.future_dates
    bridge_preds = [float(recent_df["Close"].iloc[-1])] + forecast.future_pred
    fig_main.add_trace(
        go.Scatter(
            x=bridge_dates,
            y=bridge_preds,
            name="LSTM Forecast",
            mode="lines+markers",
            line=dict(color="#10b981", width=2.5, dash="dash"),
        )
    )
    fig_main.add_trace(
        go.Scatter(
            x=forecast.future_dates + forecast.future_dates[::-1],
            y=forecast.future_upper + forecast.future_lower[::-1],
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% Confidence Band",
        )
    )
    fig_main.update_layout(
        height=470,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        yaxis_title="Price (₹)",
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_main, use_container_width=True)

    forecast_table = pd.DataFrame(
        {
            "Date": forecast.future_dates,
            "Predicted Close (₹)": forecast.future_pred,
            "Lower 95% (₹)": forecast.future_lower,
            "Upper 95% (₹)": forecast.future_upper,
        }
    )
    st.dataframe(forecast_table, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Forecast CSV",
        data=forecast_table.to_csv(index=False).encode("utf-8"),
        file_name=f"{ticker}_lstm_forecast.csv",
        mime="text/csv",
    )

with tab_news:
    col_sum, col_dist = st.columns([1, 2])
    with col_sum:
        st.markdown("#### Sentiment Breakdown")
        st.metric("Overall Compound Score", f"{sentiment.overall_score:+.3f}", sentiment.label)
        st.write(f"🟢 Positive: **{sentiment.positive_count}**")
        st.write(f"🟡 Neutral: **{sentiment.neutral_count}**")
        st.write(f"🔴 Negative: **{sentiment.negative_count}**")
    with col_dist:
        fig_sent = go.Figure(
            data=[
                go.Bar(
                    x=["Positive", "Neutral", "Negative"],
                    y=[
                        sentiment.positive_count,
                        sentiment.neutral_count,
                        sentiment.negative_count,
                    ],
                    marker_color=["#10b981", "#f59e0b", "#ef4444"],
                )
            ]
        )
        fig_sent.update_layout(
            height=240,
            template="plotly_dark",
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis_title="Articles",
        )
        st.plotly_chart(fig_sent, use_container_width=True)

    st.markdown("#### Latest Market Headlines")
    if not sentiment.articles:
        st.info("No recent news headlines found for this ticker.")
    else:
        for art in sentiment.articles:
            badge = "🟢" if art.sentiment == "Positive" else ("🔴" if art.sentiment == "Negative" else "🟡")
            link_md = f"[{art.title}]({art.link})" if art.link else art.title
            st.markdown(
                f'<div class="news-card">{badge} <strong>{art.sentiment} ({art.score:+.2f})</strong> — '
                f"{link_md}<br><small>{art.publisher} • {art.published}</small></div>",
                unsafe_allow_html=True,
            )

with tab_technicals:
    c_sig1, c_sig2 = st.columns([1, 1])
    with c_sig1:
        st.markdown("#### Hybrid Signal Score Components")
        fig_sig = go.Figure(
            go.Bar(
                x=[signal.lstm_score, signal.sentiment_score, signal.technical_score, signal.composite_score],
                y=["LSTM Forecast (50%)", "News Sentiment (25%)", "Technicals (25%)", "Composite Score"],
                orientation="h",
                marker_color=[
                    "#10b981" if v >= 0 else "#ef4444"
                    for v in [
                        signal.lstm_score,
                        signal.sentiment_score,
                        signal.technical_score,
                        signal.composite_score,
                    ]
                ],
            )
        )
        fig_sig.update_layout(
            height=260,
            template="plotly_dark",
            xaxis=dict(range=[-1, 1], title="Signal Score (-1 Bearish to +1 Bullish)"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_sig, use_container_width=True)

    with c_sig2:
        st.markdown("#### Advisory Rationale")
        for r in signal.reasons:
            st.write(f"- {r}")

    st.markdown("#### RSI-14 & MACD Momentum (Last 180 Trading Days)")
    recent_tech = df_hist.tail(180)
    fig_tech = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    fig_tech.add_trace(
        go.Scatter(x=recent_tech.index, y=recent_tech["RSI_14"], name="RSI-14", line=dict(color="#38bdf8")),
        row=1,
        col=1,
    )
    fig_tech.add_hline(y=70, line_dash="dot", line_color="#ef4444", row=1, col=1)
    fig_tech.add_hline(y=30, line_dash="dot", line_color="#10b981", row=1, col=1)
    fig_tech.add_trace(
        go.Scatter(x=recent_tech.index, y=recent_tech["MACD"], name="MACD", line=dict(color="#10b981")),
        row=2,
        col=1,
    )
    fig_tech.add_trace(
        go.Scatter(
            x=recent_tech.index,
            y=recent_tech["MACD_Signal"],
            name="Signal",
            line=dict(color="#f59e0b"),
        ),
        row=2,
        col=1,
    )
    fig_tech.update_layout(height=420, template="plotly_dark", margin=dict(l=10, r=10, t=15, b=10))
    st.plotly_chart(fig_tech, use_container_width=True)

with tab_eval:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test MAPE", f"{forecast.metrics['mape']:.2f}%")
    m2.metric("Test RMSE", f"₹{forecast.metrics['rmse']:,.2f}")
    m3.metric("Test MAE", f"₹{forecast.metrics['mae']:,.2f}")
    m4.metric("Directional Accuracy", f"{forecast.metrics['directional_accuracy']:.1f}%")

    st.markdown("#### Held-Out Test Set: Actual vs. LSTM Predicted Close")
    fig_eval = go.Figure()
    fig_eval.add_trace(
        go.Scatter(
            x=forecast.test_dates,
            y=forecast.y_test_actual,
            name="Actual Close",
            line=dict(color="#38bdf8", width=2),
        )
    )
    fig_eval.add_trace(
        go.Scatter(
            x=forecast.test_dates,
            y=forecast.y_test_pred,
            name="LSTM Predicted",
            line=dict(color="#10b981", width=2),
        )
    )
    fig_eval.update_layout(
        height=380,
        template="plotly_dark",
        yaxis_title="Price (₹)",
        margin=dict(l=10, r=10, t=15, b=10),
    )
    st.plotly_chart(fig_eval, use_container_width=True)

    if forecast.train_losses:
        st.markdown("#### Training vs. Validation Loss (Huber)")
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(y=forecast.train_losses, name="Train Loss", line=dict(color="#38bdf8")))
        fig_loss.add_trace(go.Scatter(y=forecast.val_losses, name="Val Loss", line=dict(color="#f59e0b")))
        fig_loss.update_layout(
            height=260,
            template="plotly_dark",
            xaxis_title="Epoch",
            yaxis_title="Loss",
            margin=dict(l=10, r=10, t=15, b=10),
        )
        st.plotly_chart(fig_loss, use_container_width=True)
