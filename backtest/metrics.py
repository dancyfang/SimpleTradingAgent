"""Performance metrics for backtest results."""

import numpy as np
import pandas as pd


def total_return(values: pd.Series) -> float:
    """Total return as a decimal (0.15 = 15%)."""
    return (values.iloc[-1] / values.iloc[0]) - 1


def annualised_return(values: pd.Series, trading_days: int = 252) -> float:
    n_days = len(values)
    if n_days < 2:
        return 0.0
    return (1 + total_return(values)) ** (trading_days / n_days) - 1


def max_drawdown(values: pd.Series) -> float:
    """Maximum peak-to-trough decline as a decimal (−0.20 = −20%)."""
    rolling_max = values.cummax()
    drawdown = (values - rolling_max) / rolling_max
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0, trading_days: int = 252) -> float:
    """Annualised Sharpe ratio. `returns` should be daily decimal returns."""
    excess = returns - risk_free / trading_days
    if excess.std() == 0:
        return 0.0
    return float((excess.mean() / excess.std()) * np.sqrt(trading_days))


def win_rate(returns: pd.Series) -> float:
    """Fraction of trading days with positive returns."""
    nonzero = returns.dropna().replace(0, np.nan).dropna()
    if len(nonzero) == 0:
        return 0.0
    return float((nonzero > 0).mean())


def summary(results: pd.DataFrame) -> dict:
    """Return a dict of all key metrics for a backtest results DataFrame."""
    strat = results["portfolio_value"]
    bh    = results["buyhold_value"]
    sr    = results["strategy_return"].fillna(0)
    bhr   = results["buyhold_return"].fillna(0)

    return {
        "strategy_total_return":     f"{total_return(strat)*100:+.2f}%",
        "buyhold_total_return":      f"{total_return(bh)*100:+.2f}%",
        "alpha":                     f"{(total_return(strat) - total_return(bh))*100:+.2f}%",
        "strategy_annualised":       f"{annualised_return(strat)*100:+.2f}%",
        "buyhold_annualised":        f"{annualised_return(bh)*100:+.2f}%",
        "max_drawdown":              f"{max_drawdown(strat)*100:.2f}%",
        "sharpe_ratio":              f"{sharpe_ratio(sr):.2f}",
        "win_rate":                  f"{win_rate(sr)*100:.1f}%",
        "buyhold_sharpe":            f"{sharpe_ratio(bhr):.2f}",
    }
