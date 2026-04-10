"""
Evaluation runner: runs the agent on a sample of dev examples and reports metrics.

Usage:
    PYTHONPATH=. poetry run python src/evaluation/runner.py --n 50
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage

from src.agent.graph import get_graph
from src.evaluation.metrics import evaluate_answer, AnswerResult


def run_evaluation(data_path: Path, n: int = 50) -> None:
    with open(data_path) as f:
        examples = json.load(f)

    examples = examples[:n]
    graph = get_graph()

    results: list[AnswerResult] = []
    errors = 0

    for i, ex in enumerate(examples):
        raw_question = ex["qa"]["question"]
        gold_answer = ex["qa"]["answer"]

        # Inject company/year so the agent grounds retrieval to the correct filing.
        doc_parts = ex.get("id", "").split("/")
        ticker = doc_parts[0] if len(doc_parts) >= 1 else ""
        year = doc_parts[1] if len(doc_parts) >= 2 else ""
        if ticker and year:
            question = f"[Source document: {ticker} {year} 10-K] {raw_question}"
        else:
            question = raw_question

        print(f"[{i+1}/{n}] Q: {raw_question}")
        print(f"       Gold: {gold_answer}")

        try:
            state = {"messages": [HumanMessage(content=question)]}
            output = graph.invoke(state)
            predicted = output["messages"][-1].content
            from src.evaluation.metrics import _extract_number
            first_line = predicted.strip().split("\n")[0]
            predicted_short = first_line if _extract_number(first_line) is not None else predicted.strip()

            result = evaluate_answer(question, gold_answer, predicted_short)
            results.append(result)

            status = "✓" if result.numeric_match else "✗"
            print(f"       Pred: {predicted_short}")
            print(f"       {status} numeric_match={result.numeric_match}  "
                  f"err={result.numeric_error:.4f}" if result.numeric_error is not None
                  else f"       {status} numeric_match={result.numeric_match}")
        except Exception as e:
            print(f"       ERROR: {e}")
            errors += 1

        print()

    # --- Summary ---
    total = len(results)
    exact = sum(r.exact_match for r in results)
    numeric = sum(r.numeric_match for r in results)
    numeric_results = [r for r in results if r.numeric_error is not None]
    avg_err = (sum(r.numeric_error for r in numeric_results) / len(numeric_results)
               if numeric_results else None)

    print("=" * 50)
    print(f"Evaluated: {total} examples  |  Errors: {errors}")
    print(f"Exact match:   {exact}/{total} ({exact/total*100:.1f}%)")
    print(f"Numeric match: {numeric}/{total} ({numeric/total*100:.1f}%)")
    if avg_err is not None:
        print(f"Avg relative error: {avg_err:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="Number of dev examples to evaluate")
    parser.add_argument("--data", type=str, default="data/dev.json", help="Path to eval data")
    args = parser.parse_args()

    run_evaluation(Path(args.data), n=args.n)
