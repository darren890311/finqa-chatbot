"""
Terminal chatbot interface for FinQA agent.

Usage:
    poetry run python -m src.agent.chat
    # or with PYTHONPATH:
    PYTHONPATH=. poetry run python src/agent/chat.py
"""

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage

from src.agent.graph import get_graph


def run_chat():
    graph = get_graph()
    print("FinQA Chatbot (type 'quit' to exit)\n")

    while True:
        question = input("You: ").strip()
        if not question or question.lower() in ("quit", "exit"):
            break

        state = {"messages": [HumanMessage(content=question)]}
        result = graph.invoke(state)

        # Last message is the final answer
        final = result["messages"][-1]
        print(f"\nAssistant: {final.content}\n")


if __name__ == "__main__":
    run_chat()
