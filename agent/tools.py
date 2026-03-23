"""Market data tools used by the Market Analyst node.

Each tool accepts an explicit `end_date` / `curr_date` parameter so
backtesting never accidentally fetches future data. The Market Analyst's
system prompt instructs it to always pass `analysis_date` as that date.

Extension points:
- Add `get_news(ticker, end_date)` for a News Analyst.
- Add `get_financials(ticker)` for a Fundamentals Analyst.
- Swap `yfinance` for another data source by changing the implementation
  without touching the tool signatures.
"""

from typing import Annotated
from datetime import datetime
from dateutil.relativedelta import relativedelta

import yfinance as yf
import pandas as pd
from stockstats import wrap as stockstats_wrap
from langchain_core.tools import tool


# ── Helpers ───────────────────────────────────────────────────────────────────

def _yf_retry(fn, retries: int = 3, delay: float = 2.0):
    """Call fn(), retrying on transient network errors."""
    import time
    last_err = None
    for _ in range(retries):
        try:
            return fn()
        except Exception as e:
            last_err = e
            time.sleep(delay)
    raise last_err


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise yfinance DataFrame for stockstats compatibility."""
    df = df.copy()
    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] if col[1] == "" else col[0] for col in df.columns]
    df.columns = [c.lower() for c in df.columns]
    # Ensure 'date' column exists
    if "date" not in df.columns:
        df = df.reset_index()
        if df.columns[0] != "date":
            df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def get_stock_data(
    ticker: Annotated[str, "Stock ticker symbol (e.g. AAPL)"],
    start_date: Annotated[str, "Start date in YYYY-MM-DD format"],
    end_date: Annotated[str, "End date in YYYY-MM-DD format — must be <= analysis_date"],
) -> str:
    """Fetch OHLCV price history for a stock. Use end_date = analysis_date to avoid lookahead."""
    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    ticker_obj = yf.Ticker(ticker.upper())
    data = _yf_retry(lambda: ticker_obj.history(start=start_date, end=end_date))

    if data.empty:
        return f"No price data found for {ticker} between {start_date} and {end_date}."

    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)

    for col in ["Open", "High", "Low", "Close"]:
        if col in data.columns:
            data[col] = data[col].round(2)

    header = (
        f"# OHLCV data for {ticker.upper()} from {start_date} to {end_date}\n"
        f"# Records: {len(data)}\n\n"
    )
    return header + data[["Open", "High", "Low", "Close", "Volume"]].to_csv()


@tool
def get_stock_indicator(
    ticker: Annotated[str, "Stock ticker symbol (e.g. AAPL)"],
    indicator: Annotated[
        str,
        "Technical indicator name. Supported: close_50_sma, close_200_sma, close_10_ema, "
        "macd, macds, macdh, rsi, boll, boll_ub, boll_lb, atr, vwma, mfi",
    ],
    curr_date: Annotated[str, "The analysis date (YYYY-MM-DD) — data beyond this date is excluded"],
    look_back_days: Annotated[int, "How many calendar days of indicator values to return"] = 30,
) -> str:
    """Calculate a technical indicator for a stock up to curr_date.
    Always pass curr_date = analysis_date to avoid lookahead bias.
    """
    SUPPORTED = {
        "close_50_sma": "50-day SMA: medium-term trend direction.",
        "close_200_sma": "200-day SMA: long-term trend benchmark / golden-death cross.",
        "close_10_ema": "10-day EMA: short-term momentum.",
        "macd": "MACD line: trend-momentum crossover signal.",
        "macds": "MACD signal line: EMA of MACD, use for crossovers.",
        "macdh": "MACD histogram: gap between MACD and signal, shows momentum strength.",
        "rsi": "RSI(14): overbought >70, oversold <30.",
        "boll": "Bollinger mid-band (20-day SMA).",
        "boll_ub": "Bollinger upper band (mid + 2σ): overbought zone.",
        "boll_lb": "Bollinger lower band (mid − 2σ): oversold zone.",
        "atr": "ATR(14): volatility measure for stop-loss sizing.",
        "vwma": "VWMA: volume-weighted moving average, confirms trend with volume.",
        "mfi": "MFI(14): money-flow momentum, overbought >80, oversold <20.",
    }

    if indicator not in SUPPORTED:
        return f"Unsupported indicator '{indicator}'. Choose from: {list(SUPPORTED.keys())}"

    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start_dt = curr_dt - relativedelta(years=2)  # enough history for 200-day SMA

    # Fetch and cache in a temp CSV so stockstats can compute
    data = _yf_retry(lambda: yf.download(
        ticker.upper(),
        start=start_dt.strftime("%Y-%m-%d"),
        end=curr_date,
        multi_level_index=False,
        progress=False,
        auto_adjust=True,
    ))

    if data is None or data.empty:
        return f"No data available for {ticker} up to {curr_date}."

    df = _clean_df(data.reset_index())
    stock = stockstats_wrap(df)
    stock[indicator]  # triggers calculation

    before_dt = curr_dt - relativedelta(days=look_back_days)
    recent = df[df["date"] >= before_dt][["date", indicator]].dropna()

    if recent.empty:
        return f"Could not calculate {indicator} for {ticker} up to {curr_date}."

    lines = [f"{row['date'].strftime('%Y-%m-%d')}: {row[indicator]:.4f}"
             for _, row in recent.iterrows()]

    return (
        f"## {indicator} for {ticker.upper()} (last {look_back_days} days up to {curr_date})\n\n"
        + "\n".join(lines)
        + f"\n\n{SUPPORTED[indicator]}"
    )


def get_market_analyst_tools() -> list:
    """Return the tool list for the Market Analyst. Add tools here to extend."""
    return [get_stock_data, get_stock_indicator]
