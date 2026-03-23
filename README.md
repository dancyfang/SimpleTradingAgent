# SimpleTradingAgents

A minimal, readable LangGraph trading agent you can run, backtest, and extend.

Built as a learning scaffold on top of [TradingAgents](https://github.com/TauricResearch/TradingAgents). The goal is to keep every design decision visible so you can iterate on it confidently.

---

## What it does

1. **Market Analyst** fetches price history and technical indicators (RSI, MACD, Bollinger Bands, etc.) via yfinance + stockstats — no API key required for data.
2. **Bull & Bear Researchers** debate the stock using the analyst's report.
3. **Research Manager** reads the debate and outputs a **BUY / HOLD / SELL** signal.
4. **Backtester** runs the agent across a historical date range, tracks a simulated portfolio, and plots an equity curve vs buy-and-hold.

---

## Quick start

```bash
# 1. Clone and enter the repo
cd /path/to/SimpleTradingAgents

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your Anthropic API key
cp .env.example .env
# → edit .env and set ANTHROPIC_API_KEY=...

# 4. Single analysis
python main.py analyze --ticker AAPL --date 2024-06-01

# 5. Backtest over a date range
python main.py backtest --ticker AAPL --start 2024-01-01 --end 2024-06-30 --save
```

---

## CLI reference

```
python main.py analyze
  --ticker        Stock ticker (e.g. AAPL, TSLA, BTC-USD)
  --date          Analysis date YYYY-MM-DD
  --debate-rounds Number of bull/bear rounds (default: 1)
  --model         Anthropic model ID (default: claude-haiku-4-5-20251001)

python main.py backtest
  --ticker        Stock ticker
  --start         Start date YYYY-MM-DD
  --end           End date YYYY-MM-DD
  --capital       Starting capital in USD (default: 10000)
  --freq          Signal frequency: daily | weekly | biweekly | monthly (default: weekly)
  --debate-rounds Bull/bear rounds per signal (default: 1)
  --model         Anthropic model ID
  --save          Save chart to PNG
  --no-show       Skip opening the chart window

python main.py cache-clear
  --ticker        Clear cache for one ticker (omit to clear all)
```

**Model options** (cheapest → most capable):

| Model ID | Use when |
|---|---|
| `claude-haiku-4-5-20251001` | Backtesting, fast iteration (default) |
| `claude-sonnet-4-6` | Deeper analysis, production signals |
| `claude-opus-4-6` | Maximum reasoning quality |

---

## Project structure

```
SimpleTradingAgents/
├── main.py                  # CLI entry point (analyze, backtest, cache-clear)
├── requirements.txt
├── .env.example
│
├── agent/
│   ├── state.py             # AgentState + DebateState — the data that flows through the graph
│   ├── tools.py             # @tool functions (get_stock_data, get_stock_indicator)
│   ├── nodes.py             # Every node as a factory function — easy to test in isolation
│   ├── edges.py             # ConditionalLogic — all routing decisions in one place
│   └── graph.py             # StateGraph wiring + GraphBuilder class
│
├── backtest/
│   ├── engine.py            # BacktestEngine — runs agent over a date range
│   └── metrics.py           # sharpe_ratio, max_drawdown, win_rate, annualised_return
│
├── viz/
│   └── charts.py            # plot_performance() — two-panel price + equity chart
│
└── cache/
    └── store.py             # JSONCache — avoids redundant API calls on re-runs
```

---

## Agent graph

```
START
  │
  ▼
Market Analyst ──► tools_market ──► (loop until no tool calls)
  │
  ▼
clear_messages  (wipes analyst messages; adds placeholder for Anthropic compatibility)
  │
  ▼
Bull Researcher
  │  ◄──────────────────────────────────────────────────────────┐
  │  count < 2 × max_debate_rounds                              │
  ▼                                                             │
Bear Researcher ──────────────────────────────────────────────►─┘
  │
  │  count >= 2 × max_debate_rounds
  ▼
Research Manager
  │
  ▼
extract_signal  (parses "FINAL DECISION: BUY/HOLD/SELL")
  │
  ▼
END  →  signal: "BUY" | "HOLD" | "SELL"
```

---

## Key design choices

| Choice | Where | Why |
|---|---|---|
| `clear_messages_node` between analyst and debate | [agent/nodes.py](agent/nodes.py) | Anthropic requires ≥ 1 message in the list. Clearing avoids sending the analyst's long tool history to debate nodes that don't need it. |
| Bull/Bear/Manager nodes build their own message list | [agent/nodes.py](agent/nodes.py) | They don't use tools, so they never need the `messages` state field. This makes each node a plain, testable function. |
| `last_speaker` field drives debate routing | [agent/edges.py](agent/edges.py) | Explicit string field is clearer and less fragile than checking whether `response.content.startswith("Bull")`. |
| Signal applied at T+1, not T | [backtest/engine.py](backtest/engine.py) | You can't trade on the same day you analyse. The signal from analysis date T is executed at the open of T+1 to prevent lookahead bias. |
| Results cached per `ticker_date.json` | [cache/store.py](cache/store.py) | Re-running a backtest over the same range costs zero additional API calls. |
| `stockstats` for indicators, `yfinance` for price | [agent/tools.py](agent/tools.py) | stockstats computes RSI/MACD/Bollinger Bands in one vectorised pass over historical data; yfinance handles fetching. |
| `_extract_text()` normalises LLM responses | [agent/nodes.py](agent/nodes.py) | Anthropic may return `response.content` as a list of typed blocks (e.g. with extended thinking). This keeps all nodes working regardless of content format. |
| `max_debate_rounds` parameter on `GraphBuilder` | [agent/graph.py](agent/graph.py) | Raise it to 2–3 for richer debate without touching graph wiring. |

---

## How to extend

**Add a second analyst (e.g. News)**
1. Write a `get_news(ticker, end_date)` tool in `agent/tools.py`
2. Add `news_report: str` to `AgentState` in `agent/state.py`
3. Add `create_news_analyst_node(llm)` in `agent/nodes.py` following the market analyst pattern
4. In `agent/graph.py`, chain `News Analyst` after `Market Analyst` (before `clear_messages`)

**Add more debate rounds**
```python
graph = GraphBuilder(llm, max_debate_rounds=3).build()
```

**Add a risk panel (aggressive / conservative / neutral)**
Insert three new nodes + a `RiskDebateState` between `Research Manager` and `extract_signal`, mirroring the debate pattern.

**Add memory / reflection**
Pass a `memory` object into node factories. Retrieve relevant past decisions at the start of each node and inject them into the prompt.

**Switch LLM provider**
Swap `ChatAnthropic` in `agent/graph.py` for `ChatOpenAI` or `ChatGoogleGenerativeAI`. The rest of the code is provider-agnostic.
