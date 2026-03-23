from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import MessagesState


class DebateState(TypedDict):
    bull_history: str   # Bull's arguments across all rounds
    bear_history: str   # Bear's arguments across all rounds
    history: str        # Full transcript (bull + bear interleaved)
    count: int          # Total turns taken (1 per speaker per round)
    last_speaker: str   # "bull" | "bear" | ""


class AgentState(MessagesState):
    """Shared state that flows through every node in the graph.

    Extends MessagesState so `messages` gets the add_messages reducer
    automatically — required for ToolNode compatibility.

    Extension points:
    - Add `news_report: str`, `fundamentals_report: str`, etc. for more analysts.
    - Add `memory_context: str` to pass in retrieved past decisions.
    - Add `risk_debate_state: RiskDebateState` for the 3-way risk panel.
    """

    # ── Inputs ────────────────────────────────────────────────────────────
    ticker: str          # e.g. "AAPL", "TSLA", "BTC-USD"
    analysis_date: str   # "YYYY-MM-DD" — hard cutoff; tools never exceed this

    # ── Analyst outputs ───────────────────────────────────────────────────
    market_report: str   # Written by Market Analyst after tool phase

    # ── Debate sub-state ──────────────────────────────────────────────────
    debate_state: DebateState

    # ── Final output ──────────────────────────────────────────────────────
    final_decision: str  # Raw response from Research Manager
    signal: str          # Normalised: "BUY" | "HOLD" | "SELL"
