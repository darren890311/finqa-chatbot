"""
Smoke tests: verifies the full pipeline end-to-end.
- Case 1: direct table lookup (no calculation needed)
- Case 2: multi-step math (retrieve + calculate tool)

Usage:
    PYTHONPATH=. poetry run python scripts/smoke_test.py
"""

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from src.agent.graph import get_graph

TESTS = [
    {
        "name": "Direct lookup",
        "question": "what was UNP's interest expense in 2009 in millions?",
        "gold": "600",
    },
    {
        "name": "Multi-step math (% change)",
        # UNP 2009: interest expense $600M, 2008: $511M → (600-511)/511*100 = 17.42%
        "question": "what was the percentage change in UNP's interest expense from 2008 to 2009?",
        "gold": "17.42",
    },
]


def run_test(graph, test: dict) -> None:
    print(f"\n{'=' * 60}")
    print(f"Test: {test['name']}")
    print(f"Q:    {test['question']}")
    print(f"Gold: {test['gold']}")
    print(f"{'=' * 60}")

    state = {"messages": [HumanMessage(content=test["question"])]}
    result = graph.invoke(state)

    print("--- Agent trace ---")
    for msg in result["messages"]:
        name = type(msg).__name__
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"[{name}] tool_call: {tc['name']}({tc['args']})")
        elif hasattr(msg, "name") and msg.name:
            print(f"[ToolMessage:{msg.name}] {str(msg.content)[:300]}")
        elif hasattr(msg, "content") and msg.content:
            print(f"[{name}] {msg.content}")
        print()

    final = result["messages"][-1].content
    print(f"Final answer: {final}")
    print(f"Gold answer:  {test['gold']}")


def main():
    graph = get_graph()
    for test in TESTS:
        run_test(graph, test)


if __name__ == "__main__":
    main()
