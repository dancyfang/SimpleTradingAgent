"""BacktestEngine: runs the trading agent across historical dates.

Lookahead-bias prevention
─────────────────────────
- The agent is invoked with `analysis_date = T`.
- Tools fetch data with `end_date = T` (enforced by tool signatures + prompt).
- The resulting signal is applied at the OPEN of the next trading day (T+1),
  so the agent never acts on information it couldn't have had.

Caching
───────
Agent results are cached to `.cache/<ticker>_<date>.json` so re-running the
same backtest range doesn't cost extra API calls.

Extension points
────────────────
- Override `_run_agent` to swap in a different graph or add logging.
- Override `_simulate_trading` for custom position sizing, short selling, etc.
- Pass `transaction_cost` to model realistic slippage.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
import yfinance as yf

from cache import JSONCache
from . import metrics as m


FrequencyT = Literal["daily", "weekly", "biweekly", "monthly"]


class BacktestEngine:
    def __init__(
        self,
        graph,
        initial_capital: float = 10_000,
        transaction_cost: float = 0.001,   # 0.1% per trade (one-way)
        cache_dir: str = ".cache",
    ):
        self.graph = graph
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.cache = JSONCache(cache_dir)

    # ── Public API ────────────────────────────────────────────────────────

    def run(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        frequency: FrequencyT = "weekly",
    ) -> pd.DataFrame:
        """Run the backtest and return a daily results DataFrame.

        Columns: date (index), price, signal, portfolio_value, buyhold_value,
                 strategy_return, buyhold_return.
        """
        prices = self._fetch_prices(ticker, start_date, end_date)
        analysis_dates = self._select_dates(prices.index, frequency)

        print(f"\nBacktesting {ticker}  |  {start_date} → {end_date}")
        print(f"Frequency: {frequency}  |  {len(analysis_dates)} agent calls\n")

        signals: dict[str, str] = {}
        for date in analysis_dates:
            date_str = date.strftime("%Y-%m-%d")
            signals[date_str] = self._run_agent(ticker, date_str)

        return self._simulate_trading(prices, signals)

    def print_summary(self, results: pd.DataFrame, ticker: str) -> None:
        stats = m.summary(results)
        width = 50
        print("\n" + "=" * width)
        print(f"  BACKTEST RESULTS: {ticker}")
        print("=" * width)
        print(f"  Period:  {results.index[0].date()} → {results.index[-1].date()}")
        print("-" * width)
        for key, val in stats.items():
            label = key.replace("_", " ").title()
            print(f"  {label:<28} {val}")
        print("=" * width + "\n")

    # ── Internal ──────────────────────────────────────────────────────────

    def _run_agent(self, ticker: str, analysis_date: str) -> str:
        """Run the graph for one date, using cache when available."""
        cached = self.cache.get(ticker, analysis_date)
        if cached:
            signal = cached.get("signal", "HOLD")
            print(f"  [cache]  {analysis_date}  →  {signal}")
            return signal

        initial_state = {
            "messages": [],
            "ticker": ticker,
            "analysis_date": analysis_date,
            "market_report": "",
            "debate_state": {
                "bull_history": "",
                "bear_history": "",
                "history": "",
                "count": 0,
                "last_speaker": "",
            },
            "final_decision": "",
            "signal": "",
        }

        result = self.graph.invoke(
            initial_state,
            config={"recursion_limit": 50},
        )

        signal = result.get("signal", "HOLD")

        self.cache.set(ticker, analysis_date, {
            "ticker": ticker,
            "analysis_date": analysis_date,
            "signal": signal,
            "final_decision": result.get("final_decision", ""),
            "market_report": result.get("market_report", ""),
            "debate_history": result.get("debate_state", {}).get("history", ""),
        })

        print(f"  [agent]  {analysis_date}  →  {signal}")
        return signal

    def _fetch_prices(self, ticker: str, start_date: str, end_date: str) -> pd.Series:
        data = yf.Ticker(ticker).history(start=start_date, end=end_date)
        if data.empty:
            raise ValueError(f"No price data for {ticker} ({start_date} – {end_date})")
        if data.index.tz is not None:
            data.index = data.index.tz_localize(None)
        return data["Close"].rename(ticker)

    def _select_dates(
        self,
        trading_days: pd.DatetimeIndex,
        frequency: FrequencyT,
    ) -> pd.DatetimeIndex:
        step = {"daily": 1, "weekly": 5, "biweekly": 10, "monthly": 21}.get(frequency, 5)
        return trading_days[::step]

    def _simulate_trading(
        self,
        prices: pd.Series,
        signals: dict[str, str],   # analysis_date → signal
    ) -> pd.DataFrame:
        """Convert agent signals to a daily equity curve.

        Signal execution:
          - Signal on day T is applied at the OPEN of day T+1.
          - Here we simplify to end-of-day T+1 (conservative assumption).
          - Transaction cost is deducted on every trade.
        """
        capital = self.initial_capital
        shares = 0.0
        position = "OUT"   # "LONG" | "OUT"

        # Carry the last known signal forward to every trading day
        daily_signal: list[str] = []
        last_signal = "HOLD"
        for date, price in prices.items():
            date_str = date.strftime("%Y-%m-%d")
            if date_str in signals:
                last_signal = signals[date_str]
            daily_signal.append(last_signal)

        portfolio_values: list[float] = []
        applied_signals: list[str] = []

        bh_shares = self.initial_capital / prices.iloc[0]

        for i, (date, price) in enumerate(prices.items()):
            new_signal = daily_signal[i]

            # Execute trade: signal from yesterday applied today
            if i > 0:
                prev_signal = daily_signal[i - 1]

                if prev_signal == "BUY" and position == "OUT":
                    # Enter long
                    cost = capital * self.transaction_cost
                    shares = (capital - cost) / price
                    capital = 0.0
                    position = "LONG"

                elif prev_signal == "SELL" and position == "LONG":
                    # Exit long
                    proceeds = shares * price
                    cost = proceeds * self.transaction_cost
                    capital = proceeds - cost
                    shares = 0.0
                    position = "OUT"

            portfolio_value = capital + shares * price
            portfolio_values.append(portfolio_value)
            applied_signals.append(position)

        results = pd.DataFrame(
            {
                "price": prices.values,
                "signal": applied_signals,
                "portfolio_value": portfolio_values,
                "buyhold_value": [bh_shares * p for p in prices.values],
            },
            index=prices.index,
        )

        results["strategy_return"] = results["portfolio_value"].pct_change()
        results["buyhold_return"]  = results["buyhold_value"].pct_change()

        return results
