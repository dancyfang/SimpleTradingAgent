"""Builds and compiles the trading agent StateGraph.

The graph has three logical stages:
  1. Market Analyst  — tool-call loop (analyst ↔ tools_market)
  2. Investment Debate — bull ↔ bear for max_debate_rounds rounds
  3. Research Manager → signal extractor → END

How to extend:
  - More analysts: add nodes + ToolNodes before clear_messages, chain them
    in sequence, and collect their reports as new fields in AgentState.
  - More debate rounds: increase max_debate_rounds in GraphBuilder.
  - Risk panel: insert aggressive/conservative/neutral nodes + Portfolio Manager
    between Research Manager and extract_signal.
  - Memory: pass memory objects into the node factory functions in nodes.py.
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from .state import AgentState
from .nodes import (
    create_market_analyst_node,
    clear_messages_node,
    create_bull_node,
    create_bear_node,
    create_research_manager_node,
    extract_signal_node,
)
from .edges import ConditionalLogic
from .tools import get_market_analyst_tools


class GraphBuilder:
    """Constructs the trading agent graph.

    Args:
        llm: A ChatAnthropic (or any LangChain chat model) instance.
        max_debate_rounds: Bull+bear rounds before Research Manager decides.
            1 = bull once, bear once, then manager. Raise for richer debate.
    """

    def __init__(self, llm: ChatGoogleGenerativeAI, max_debate_rounds: int = 1):
        self.llm = llm
        self.logic = ConditionalLogic(max_debate_rounds)

    def build(self):
        """Compile and return a runnable LangGraph graph."""
        wf = StateGraph(AgentState)

        # ── Register nodes ────────────────────────────────────────────────
        wf.add_node("Market Analyst",    create_market_analyst_node(self.llm))
        wf.add_node("tools_market",      ToolNode(get_market_analyst_tools()))
        wf.add_node("clear_messages",    clear_messages_node)
        wf.add_node("Bull Researcher",   create_bull_node(self.llm))
        wf.add_node("Bear Researcher",   create_bear_node(self.llm))
        wf.add_node("Research Manager",  create_research_manager_node(self.llm))
        wf.add_node("extract_signal",    extract_signal_node)

        # ── Edges ─────────────────────────────────────────────────────────

        # Stage 1: analyst ↔ tools loop
        wf.add_edge(START, "Market Analyst")
        wf.add_conditional_edges(
            "Market Analyst",
            self.logic.should_continue_market,
            ["tools_market", "clear_messages"],
        )
        wf.add_edge("tools_market", "Market Analyst")

        # Stage 2: debate
        wf.add_edge("clear_messages", "Bull Researcher")
        wf.add_conditional_edges(
            "Bull Researcher",
            self.logic.should_continue_debate,
            {"Bear Researcher": "Bear Researcher", "Research Manager": "Research Manager"},
        )
        wf.add_conditional_edges(
            "Bear Researcher",
            self.logic.should_continue_debate,
            {"Bull Researcher": "Bull Researcher", "Research Manager": "Research Manager"},
        )

        # Stage 3: decision
        wf.add_edge("Research Manager", "extract_signal")
        wf.add_edge("extract_signal",   END)

        return wf.compile()


def build_graph(max_debate_rounds: int = 1, model: str = "gemini-2.5-flash"):
    """Convenience function: create LLM + graph in one call.

    Uses gemini-2.0-flash by default for cost efficiency during backtesting.
    Switch to gemini-2.0-pro or gemini-1.5-pro for deeper analysis.
    """
    import os
    from dotenv import load_dotenv
    load_dotenv()

    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=os.getenv("GEMINI_API_KEY"),
        max_tokens=4096,
        convert_system_message_to_human=True,
    )
    return GraphBuilder(llm, max_debate_rounds).build()
