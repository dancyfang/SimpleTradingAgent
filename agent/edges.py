"""Conditional routing logic for the trading agent graph.

All routing decisions live here, separate from node logic and graph wiring.
This makes it easy to change flow without touching nodes or graph.py.

Extension points:
- Add `should_continue_risk_analysis` for a 3-way risk debate panel.
- Add `should_continue_news`, `should_continue_fundamentals`, etc. for more analysts.
"""

from .state import AgentState


class ConditionalLogic:
    """Holds all edge routing functions for the graph.

    Args:
        max_debate_rounds: Number of full bull+bear rounds before the
            Research Manager steps in. Default 1 = bull speaks once,
            bear responds once, then manager decides.
    """

    def __init__(self, max_debate_rounds: int = 1):
        self.max_debate_rounds = max_debate_rounds

    # ── Market Analyst loop ───────────────────────────────────────────────

    def should_continue_market(self, state: AgentState) -> str:
        """Loop back through tools if the analyst made a tool call; otherwise clear messages."""
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools_market"
        return "clear_messages"

    # ── Investment debate ─────────────────────────────────────────────────

    def should_continue_debate(self, state: AgentState) -> str:
        """Cycle bull→bear for max_debate_rounds, then hand off to Research Manager.

        count tracks total speaker turns:
          - After bull speaks:  count = 1, last_speaker = "bull"  → route to Bear
          - After bear speaks:  count = 2, last_speaker = "bear"  → if 2 >= 2*rounds, route to Manager
          - With 2 rounds:      count must reach 4 before routing to Manager
        """
        debate = state["debate_state"]

        if debate["count"] >= 2 * self.max_debate_rounds:
            return "Research Manager"

        if debate["last_speaker"] == "bull":
            return "Bear Researcher"

        return "Bull Researcher"
