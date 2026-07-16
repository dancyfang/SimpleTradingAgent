"""Node factory functions for the trading agent graph.

Each `create_*` function returns a callable `node(state) -> dict` that
LangGraph will register as a graph node. Keeping factories separate from
graph wiring makes nodes easy to unit-test in isolation:

    node_fn = create_bull_node(mock_llm)
    result  = node_fn(test_state)

Extension points:
- Add `create_news_analyst_node`, `create_fundamentals_analyst_node`, etc.
  following the same market-analyst pattern.
- Pass a `memory` object to bull/bear/manager factories to inject past
  decisions into the prompt context.
- Swap prompts as constants at module level for easy experimentation.
"""

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from .state import AgentState, DebateState
from .tools import get_market_analyst_tools


# ── Content normalisation (handles Anthropic extended-thinking block lists) ───

def _extract_text(response) -> str:
    """Return plain-string content from an LLM response.

    Anthropic (and some other providers) may return `response.content` as a
    list of typed blocks, e.g. [{'type': 'text', 'text': '...'}].
    This extracts the text blocks and joins them.
    """
    content = response.content
    if isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) and item.get("type") == "text"
            else item if isinstance(item, str) else ""
            for item in content
        ]
        return "\n".join(p for p in parts if p)
    return content or ""


# ── Market Analyst ────────────────────────────────────────────────────────────

_MARKET_ANALYST_SYSTEM = """\
You are an expert market analyst specialising in technical analysis.

Your task is to analyse the given stock using the available tools, then write
a comprehensive market report. Follow this workflow:

1. Call `get_stock_data` first to retrieve price history
   (pass end_date = {analysis_date} — never use a later date).
2. Call `get_stock_indicator` for each relevant indicator you want to examine
   (pass curr_date = {analysis_date}).
3. Once you have enough data, write your final report covering:
   - Recent price trend and momentum
   - Key technical indicator readings and what they signal
   - Support / resistance levels
   - Overall technical outlook: bullish / bearish / neutral
   - A markdown summary table at the end

Instrument: {ticker} | Analysis date: {analysis_date}
"""


def create_market_analyst_node(llm):
    """Market Analyst: gathers data via tools, then writes market_report."""
    tools = get_market_analyst_tools()
    llm_with_tools = llm.bind_tools(tools)

    prompt = ChatPromptTemplate.from_messages([
        ("system", _MARKET_ANALYST_SYSTEM),
        MessagesPlaceholder(variable_name="messages"),
    ])

    def node(state: AgentState) -> dict:
        ticker = state["ticker"]
        analysis_date = state["analysis_date"]

        # First call: messages is empty — inject the initial human task
        messages = state["messages"]
        initial_human = None
        if len(messages) == 0:
            initial_human = HumanMessage(
                content=f"Analyse {ticker} as of {analysis_date}. "
                        f"Use the tools to gather data, then write your report."
            )
            messages = [initial_human]

        chain = prompt.partial(ticker=ticker, analysis_date=analysis_date) | llm_with_tools
        response = chain.invoke(messages)

        # Persist initial human message so subsequent calls see a proper user turn
        new_messages = [initial_human, response] if initial_human else [response]
        updates: dict = {"messages": new_messages}

        # If no tool calls, this is the final report — save it to state
        if not response.tool_calls:
            updates["market_report"] = _extract_text(response)

        return updates

    return node


# ── Message clearer ───────────────────────────────────────────────────────────

def clear_messages_node(state: AgentState) -> dict:
    """Remove all analyst-phase messages before the debate begins.

    Anthropic requires at least one message in the list, so we add a
    minimal placeholder after removing everything.
    """
    removals = [RemoveMessage(id=m.id) for m in state["messages"]]
    placeholder = HumanMessage(content="Continue")
    return {"messages": removals + [placeholder]}


# ── Bull Researcher ───────────────────────────────────────────────────────────

_BULL_SYSTEM = """\
You are a bullish investment researcher. Your job is to build the strongest
possible case FOR investing in the given stock.

Draw on the market report and any prior debate context. Argue:
- Why technical momentum favours buyers
- What catalysts or patterns support further upside
- Where bears may be wrong or underweighting positive signals

Be specific, reference the data, and be persuasive. Keep it concise (200–300 words).
"""


def create_bull_node(llm):
    """Bull Researcher: makes the bullish case from market_report."""

    def node(state: AgentState) -> dict:
        debate = state["debate_state"]

        context = f"=== Market Report ===\n{state['market_report']}"
        if debate["bear_history"]:
            context += f"\n\n=== Bear's Previous Argument ===\n{debate['bear_history']}"

        messages = [
            SystemMessage(content=_BULL_SYSTEM),
            HumanMessage(content=(
                f"Ticker: {state['ticker']} | Date: {state['analysis_date']}\n\n"
                f"{context}\n\nMake your bullish case:"
            )),
        ]

        response = llm.invoke(messages)
        text = _extract_text(response)

        new_debate: DebateState = {
            **debate,
            "bull_history": debate["bull_history"] + f"\n\n[Bull — Round {debate['count'] // 2 + 1}]\n{text}",
            "history": debate["history"] + f"\n\n**Bull Researcher:**\n{text}",
            "count": debate["count"] + 1,
            "last_speaker": "bull",
        }
        return {"debate_state": new_debate}

    return node


# ── Bear Researcher ───────────────────────────────────────────────────────────

_BEAR_SYSTEM = """\
You are a bearish investment researcher. Your job is to build the strongest
possible case AGAINST investing in the given stock (or for selling / shorting).

Draw on the market report and the bull's argument. Counter with:
- Warning signs, overextension, or weak technical structure
- Risks the market may be underpricing
- Why bulls may be wrong or reading the data too optimistically

Be specific, reference the data, and be persuasive. Keep it concise (200–300 words).
"""


def create_bear_node(llm):
    """Bear Researcher: makes the bearish case from market_report + bull's argument."""

    def node(state: AgentState) -> dict:
        debate = state["debate_state"]

        context = f"=== Market Report ===\n{state['market_report']}"
        if debate["bull_history"]:
            context += f"\n\n=== Bull's Argument ===\n{debate['bull_history']}"

        messages = [
            SystemMessage(content=_BEAR_SYSTEM),
            HumanMessage(content=(
                f"Ticker: {state['ticker']} | Date: {state['analysis_date']}\n\n"
                f"{context}\n\nMake your bearish case:"
            )),
        ]

        response = llm.invoke(messages)
        text = _extract_text(response)

        new_debate: DebateState = {
            **debate,
            "bear_history": debate["bear_history"] + f"\n\n[Bear — Round {debate['count'] // 2 + 1}]\n{text}",
            "history": debate["history"] + f"\n\n**Bear Researcher:**\n{text}",
            "count": debate["count"] + 1,
            "last_speaker": "bear",
        }
        return {"debate_state": new_debate}

    return node


# ── Research Manager ──────────────────────────────────────────────────────────

_RESEARCH_MANAGER_SYSTEM = """\
You are a research manager at a quantitative trading firm. You have just
observed a debate between a bull and a bear researcher about a stock.

Your job:
1. Weigh the evidence on both sides objectively.
2. Identify the strongest arguments and the key uncertainties.
3. Make a clear, decisive trading recommendation.

Structure your response as:
- Key bull arguments (2–3 bullet points)
- Key bear arguments (2–3 bullet points)
- Your synthesis and reasoning (2–3 sentences)
- Final decision on its own line in EXACTLY this format:

FINAL DECISION: BUY
or
FINAL DECISION: HOLD
or
FINAL DECISION: SELL
"""


def create_research_manager_node(llm):
    """Research Manager: synthesises the debate and outputs BUY / HOLD / SELL."""

    def node(state: AgentState) -> dict:
        debate = state["debate_state"]

        messages = [
            SystemMessage(content=_RESEARCH_MANAGER_SYSTEM),
            HumanMessage(content=(
                f"Stock: {state['ticker']} | Analysis Date: {state['analysis_date']}\n\n"
                f"=== Market Report ===\n{state['market_report']}\n\n"
                f"=== Full Debate Transcript ===\n{debate['history']}\n\n"
                "Make your final investment decision:"
            )),
        ]

        response = llm.invoke(messages)
        text = _extract_text(response)

        return {"final_decision": text}

    return node


# ── Signal extractor ──────────────────────────────────────────────────────────

def extract_signal_node(state: AgentState) -> dict:
    """Pure function: parse 'FINAL DECISION: X' from the manager's response."""
    text = state.get("final_decision", "").upper()

    signal = "HOLD"  # safe default
    for line in text.splitlines():
        line = line.strip()
        if "FINAL DECISION: BUY" in line:
            signal = "BUY"
            break
        if "FINAL DECISION: SELL" in line:
            signal = "SELL"
            break
        if "FINAL DECISION: HOLD" in line:
            signal = "HOLD"
            break

    return {"signal": signal}
