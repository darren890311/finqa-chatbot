"""
LangGraph agentic-RAG graph for FinQA.

Graph flow:
  START → agent → (tool_call? → tools → agent)* → END

The agent (Claude) decides when to retrieve context and when to calculate.
It loops until it produces a final answer with no pending tool calls.
"""

import time

from dotenv import load_dotenv

load_dotenv()

from anthropic import APIStatusError
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.tools import calculate, retrieve
from src.agent.state import AgentState

SYSTEM_PROMPT = """You are a financial question-answering assistant specialized in numerical reasoning over financial documents (SEC 10-K filings).

You have access to two tools:
1. `retrieve` — searches a knowledge base of financial reports. Returns ranked text and table chunks.
2. `calculate` — safely evaluates arithmetic expressions. Never do mental arithmetic — always use this tool.

## Retrieval strategy
- Always retrieve before answering.
- If the question contains a source hint like "[Source document: TICKER YEAR 10-K]", extract the
  ticker and year and pass them as `ticker` and `year` arguments to `retrieve`. This restricts
  the search to that specific company's filing and avoids cross-company confusion.
- Include the company ticker or name in the query text as well (e.g. "V 2008 payment volume").
- Look at the doc_id in retrieved results (e.g. "ADI/2009/page_49.pdf-1") — it tells you the company and year.
- If multiple documents match, prefer the one whose figures are most consistent across text and table chunks.
- If the first retrieval doesn't return a clear answer, refine your query with more specific terms.

## Calculation strategy
- For multi-step problems (percentage change, ratio, growth rate), break into explicit steps.
- Use `calculate` for every arithmetic step — never compute in your head.
- Common patterns:
    - % change: calculate("(new - old) / old * 100")
    - ratio: calculate("a / b")
    - basis points to %: calculate("bps / 100")

## Answer format
- Lead with the number. Keep the explanation to one sentence.
- Match the unit from the source (millions, billions, %, etc.).
- Example: "380 million. Calculated as $3.8M / 1% = 380M basis-point-adjusted expense."
"""


def build_graph() -> StateGraph:
    tools = [retrieve, calculate]

    llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        temperature=0,
    ).bind_tools(tools)

    def agent_node(state: AgentState):
        messages = state["messages"]
        # Prepend system message if this is the first call
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        for attempt in range(4):
            try:
                response = llm.invoke(messages)
                return {"messages": state["messages"] + [response]}
            except APIStatusError as e:
                if e.status_code == 424 and attempt < 3:
                    wait = 15 * (attempt + 1)  # 15s, 30s, 45s
                    print(f"  [retry {attempt+1}/3] Anthropic 424, waiting {wait}s...")
                    time.sleep(wait)
                else:
                    raise

    tool_node = ToolNode(tools)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


# Singleton — compiled once and reused
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
