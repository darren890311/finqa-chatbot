"""
Smoke test: runs the agent on a single FinQA example to verify the full pipeline.

Usage:
    PYTHONPATH=. poetry run python scripts/smoke_test.py
"""

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from src.agent.graph import get_graph

# From ADI/2009/page_49.pdf — gold answer is 380
# Company name added to make retrieval tractable in open-domain setting.
QUESTION = "what is ADI's interest expense in 2009?"
GOLD = "380"


def main():
    print("=" * 60)
    print("FinQA Smoke Test")
    print("=" * 60)
    print(f"Q:    {QUESTION}")
    print(f"Gold: {GOLD}")
    print()

    graph = get_graph()
    state = {"messages": [HumanMessage(content=QUESTION)]}
    result = graph.invoke(state)

    print("--- Agent trace ---")
    for msg in result["messages"]:
        name = type(msg).__name__
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"[{name}] tool_call: {tc['name']}({tc['args']})")
        elif hasattr(msg, "name") and msg.name:
            # ToolMessage
            print(f"[ToolMessage:{msg.name}] {str(msg.content)[:200]}")
        elif hasattr(msg, "content") and msg.content:
            print(f"[{name}] {msg.content}")
        print()

    final = result["messages"][-1].content
    print("=" * 60)
    print(f"Final answer: {final}")
    print(f"Gold answer:  {GOLD}")
    print("=" * 60)


if __name__ == "__main__":
    main()
