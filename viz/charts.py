"""Visualisation helpers for backtest results.

`plot_performance` is the main entry point — it produces a two-panel figure:
  Top:    Price chart with BUY ▲ / entry-exit shading
  Bottom: Equity curve vs Buy & Hold (indexed to 100)

Extension points:
- Add `plot_drawdown(results)` for a dedicated drawdown panel.
- Add `plot_signals_table(signals_dict)` to display the agent's reasoning.
- Replace matplotlib with plotly for interactive charts.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import pandas as pd


def plot_performance(
    results: pd.DataFrame,
    ticker: str,
    save_path: str | None = None,
    show: bool = True,
) -> plt.Figure:
    """Two-panel backtest performance chart.

    Args:
        results:    DataFrame from BacktestEngine.run() with columns:
                    price, signal, portfolio_value, buyhold_value,
                    strategy_return, buyhold_return.
        ticker:     Stock ticker string, used in title/labels.
        save_path:  If provided, saves the figure to this path.
        show:       Whether to call plt.show(). Set False for scripted runs.

    Returns:
        The matplotlib Figure object.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    fig.suptitle(f"Trading Agent Backtest: {ticker}", fontsize=14, fontweight="bold")

    _plot_price_panel(ax1, results, ticker)
    _plot_equity_panel(ax2, results, ticker)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Chart saved → {save_path}")

    if show:
        plt.show()

    return fig


# ── Panel helpers ─────────────────────────────────────────────────────────────

def _plot_price_panel(ax: plt.Axes, results: pd.DataFrame, ticker: str) -> None:
    ax.plot(results.index, results["price"], color="#1f77b4", linewidth=1.5, zorder=3)
    ax.set_ylabel("Price ($)", fontsize=11)
    ax.set_title("Price Chart with Entry / Exit Signals", fontsize=11)
    ax.grid(True, alpha=0.3, zorder=0)

    # Shade background when we hold a long position
    _shade_long_regions(ax, results)

    # Mark signal transitions
    _mark_transitions(ax, results)

    long_patch = mpatches.Patch(color="green", alpha=0.15, label="Long position")
    ax.legend(handles=[long_patch], loc="upper left", fontsize=9)


def _plot_equity_panel(ax: plt.Axes, results: pd.DataFrame, ticker: str) -> None:
    # Normalise both curves to 100 so they're visually comparable
    base = results["portfolio_value"].iloc[0]
    strat_norm = results["portfolio_value"] / base * 100
    bh_norm    = results["buyhold_value"]   / base * 100

    ax.plot(results.index, strat_norm, color="#2ca02c", linewidth=2, label="Strategy")
    ax.plot(results.index, bh_norm,    color="#ff7f0e", linewidth=2,
            linestyle="--", label="Buy & Hold")
    ax.axhline(100, color="gray", linestyle=":", alpha=0.5, linewidth=1)

    ax.set_ylabel("Portfolio Value (indexed to 100)", fontsize=11)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_title("Strategy vs Buy & Hold", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

    # Annotate final values
    _annotate_final(ax, results.index[-1], strat_norm.iloc[-1], "#2ca02c")
    _annotate_final(ax, results.index[-1], bh_norm.iloc[-1],    "#ff7f0e")


# ── Utility helpers ───────────────────────────────────────────────────────────

def _shade_long_regions(ax: plt.Axes, results: pd.DataFrame) -> None:
    """Green background band for every period we hold a long position."""
    in_long = False
    start = None
    for date, row in results.iterrows():
        if row["signal"] == "LONG" and not in_long:
            in_long = True
            start = date
        elif row["signal"] != "LONG" and in_long:
            ax.axvspan(start, date, alpha=0.12, color="green", zorder=1)
            in_long = False
    if in_long and start is not None:
        ax.axvspan(start, results.index[-1], alpha=0.12, color="green", zorder=1)


def _mark_transitions(ax: plt.Axes, results: pd.DataFrame) -> None:
    """Small ▲/▼ markers at entry and exit points."""
    prev = None
    for date, row in results.iterrows():
        sig = row["signal"]
        if sig != prev:
            if sig == "LONG":
                ax.annotate(
                    "▲", xy=(date, row["price"]),
                    color="green", fontsize=11, ha="center", va="bottom", zorder=5,
                )
            elif prev == "LONG":
                ax.annotate(
                    "▼", xy=(date, row["price"]),
                    color="red", fontsize=11, ha="center", va="top", zorder=5,
                )
        prev = sig


def _annotate_final(ax: plt.Axes, date, value: float, color: str) -> None:
    ax.annotate(
        f"{value:.1f}",
        xy=(date, value),
        xytext=(6, 0),
        textcoords="offset points",
        color=color,
        fontsize=9,
        fontweight="bold",
        va="center",
    )
