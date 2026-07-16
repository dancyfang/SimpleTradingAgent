"""SimpleTradingAgents — CLI entry point.

Commands
────────
analyze  Run a single-date analysis and print the full reasoning.
backtest Run the agent over a date range and display a performance chart.

Examples
────────
# Single analysis
python main.py analyze --ticker AAPL --date 2024-06-01

# Backtest over 6 months, weekly signals, $10k starting capital
python main.py backtest --ticker AAPL --start 2024-01-01 --end 2024-06-30

# More debate rounds, save the chart, use a smarter model
python main.py backtest --ticker NVDA --start 2023-01-01 --end 2024-01-01 \\
    --debate-rounds 2 --freq weekly --model claude-sonnet-4-6 --save

# Clear the result cache for a ticker
python main.py cache-clear --ticker AAPL
"""

import argparse
import sys

from dotenv import load_dotenv
load_dotenv()


# ── Command handlers ──────────────────────────────────────────────────────────

def cmd_analyze(args) -> None:
    from agent.graph import build_graph
    import datetime

    graph = build_graph(
        max_debate_rounds=args.debate_rounds,
        model=args.model,
    )

    initial_state = {
        "messages": [],
        "ticker": args.ticker,
        "analysis_date": args.date,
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

    print(f"\nAnalysing {args.ticker} as of {args.date} …\n")
    result = graph.invoke(initial_state, config={"recursion_limit": 50})

    sep = "=" * 60
    print(f"\n{sep}")
    print("MARKET REPORT")
    print(sep)
    print(result["market_report"])

    print(f"\n{sep}")
    print("DEBATE TRANSCRIPT")
    print(sep)
    print(result["debate_state"]["history"])

    print(f"\n{sep}")
    print("RESEARCH MANAGER DECISION")
    print(sep)
    print(result["final_decision"])

    print(f"\n{'━' * 60}")
    print(f"  SIGNAL:  {result['signal']}")
    print(f"{'━' * 60}\n")

    # ── Save to log file ──────────────────────────────────────────────────
    if args.log:
        generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Extract the markdown summary table from the market report (lines with |)
        table_lines = [l for l in result["market_report"].splitlines() if l.strip().startswith("|")]
        market_table = "\n".join(table_lines) if table_lines else "_No summary table available._"

        # Extract bullet points from the final decision (lines starting with * or -)
        decision_bullets = [
            l for l in result["final_decision"].splitlines()
            if l.strip().startswith(("*", "-", "•"))
        ]
        decision_summary = "\n".join(decision_bullets) if decision_bullets else result["final_decision"]

        log_entry = f"""\
---

## {args.ticker} — {args.date}

| Field         | Value              |
| ------------- | ------------------ |
| Ticker        | {args.ticker}      |
| Analysis Date | {args.date}        |
| **Signal**    | **{result['signal']}** |
| Generated At  | {generated_at}     |
| Model         | {args.model}       |

### Technical Summary

{market_table}

### Debate — Key Arguments

{result['debate_state']['history']}

### Manager Decision

{decision_summary}

"""
        log_path = args.log
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(log_entry)
        print(f"Log appended to {log_path}")


def cmd_backtest(args) -> None:
    from agent.graph import build_graph
    from backtest.engine import BacktestEngine
    from viz.charts import plot_performance

    graph = build_graph(
        max_debate_rounds=args.debate_rounds,
        model=args.model,
    )
    engine = BacktestEngine(
        graph=graph,
        initial_capital=args.capital,
        transaction_cost=0.001,
    )

    results = engine.run(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        frequency=args.freq,
    )

    engine.print_summary(results, args.ticker)

    save_path = None
    if args.save:
        save_path = f"backtest_{args.ticker}_{args.start}_{args.end}.png"

    plot_performance(results, args.ticker, save_path=save_path, show=not args.no_show)


def cmd_cache_clear(args) -> None:
    from cache.store import JSONCache
    cache = JSONCache()
    removed = cache.clear(ticker=args.ticker)
    ticker_label = args.ticker or "all tickers"
    print(f"Cleared {removed} cache entries for {ticker_label}.")


# ── Argument parser ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trading-agent",
        description="Simple LangGraph trading agent with backtesting.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── analyze ───────────────────────────────────────────────────────────
    p_analyze = sub.add_parser("analyze", help="Single-date stock analysis.")
    p_analyze.add_argument("--ticker",        required=True, help="Stock ticker (e.g. AAPL)")
    p_analyze.add_argument("--date",          required=True, help="Analysis date YYYY-MM-DD")
    p_analyze.add_argument("--debate-rounds", type=int, default=1,
                           help="Bull/bear debate rounds (default 1)")
    p_analyze.add_argument("--model",         default="gemini-2.5-flash",
                           help="Gemini model ID")
    p_analyze.add_argument("--log",           default=None, metavar="FILE",
                           help="Append results to this Markdown log file (e.g. trading_log.md)")

    # ── backtest ──────────────────────────────────────────────────────────
    p_bt = sub.add_parser("backtest", help="Backtest over a date range.")
    p_bt.add_argument("--ticker",        required=True)
    p_bt.add_argument("--start",         required=True, help="Start date YYYY-MM-DD")
    p_bt.add_argument("--end",           required=True, help="End date YYYY-MM-DD")
    p_bt.add_argument("--capital",       type=float, default=10_000, help="Starting capital ($)")
    p_bt.add_argument("--freq",          default="weekly",
                      choices=["daily", "weekly", "biweekly", "monthly"],
                      help="How often the agent analyses the stock")
    p_bt.add_argument("--debate-rounds", type=int, default=1)
    p_bt.add_argument("--model",         default="gemini-2.5-flash")
    p_bt.add_argument("--save",          action="store_true", help="Save chart to PNG")
    p_bt.add_argument("--no-show",       action="store_true", help="Don't open chart window")

    # ── cache-clear ───────────────────────────────────────────────────────
    p_cc = sub.add_parser("cache-clear", help="Delete cached agent results.")
    p_cc.add_argument("--ticker", default=None, help="Ticker to clear (omit = clear all)")

    return parser


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "analyze":     cmd_analyze,
        "backtest":    cmd_backtest,
        "cache-clear": cmd_cache_clear,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
