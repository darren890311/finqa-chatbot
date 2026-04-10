"""
Ragas-based evaluation for FinQA agent.

Metrics used:
- Faithfulness       — is the answer grounded in retrieved context?
- FactualCorrectness — does the answer match the gold reference? (LLM-as-judge)

Combined with our custom numeric_match metric for precise number comparison.

Usage:
    PYTHONPATH=. poetry run python src/evaluation/ragas_eval.py --n 20
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics.collections.faithfulness import Faithfulness
from ragas.metrics.collections.factual_correctness import FactualCorrectness

from src.agent.graph import get_graph
from src.evaluation.metrics import evaluate_answer


def _extract_contexts(messages: list) -> list[str]:
    """Pull the text content out of all ToolMessages (retrieve calls)."""
    contexts = []
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name == "retrieve":
            contexts.append(str(msg.content))
    return contexts if contexts else [""]


def run_ragas_evaluation(data_path: Path, n: int = 20) -> None:
    with open(data_path) as f:
        examples = json.load(f)
    examples = examples[:n]

    graph = get_graph()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    faithfulness_metric = Faithfulness(llm=llm)
    correctness_metric = FactualCorrectness(llm=llm)

    ragas_samples = []
    numeric_results = []
    errors = 0

    print(f"Running agent on {n} examples...\n")

    for i, ex in enumerate(examples):
        question = ex["qa"]["question"]
        gold = ex["qa"]["answer"]

        print(f"[{i+1}/{n}] {question[:80]}")

        try:
            state = {"messages": [HumanMessage(content=question)]}
            output = graph.invoke(state)

            predicted = output["messages"][-1].content
            contexts = _extract_contexts(output["messages"])

            # Ragas sample
            ragas_samples.append(SingleTurnSample(
                user_input=question,
                response=predicted,
                retrieved_contexts=contexts,
                reference=str(gold),
            ))

            # Numeric match
            result = evaluate_answer(question, gold, predicted.split("\n")[0])
            numeric_results.append(result)

            status = "✓" if result.numeric_match else "✗"
            print(f"  {status} gold={gold} | pred={predicted[:60]}")

        except Exception as e:
            print(f"  ERROR: {e}")
            errors += 1

    print(f"\nRunning Ragas metrics on {len(ragas_samples)} samples...")
    dataset = EvaluationDataset(samples=ragas_samples)
    ragas_scores = evaluate(
        dataset,
        metrics=[faithfulness_metric, correctness_metric],
    )

    # --- Summary ---
    total = len(numeric_results)
    numeric_match = sum(r.numeric_match for r in numeric_results)
    exact_match = sum(r.exact_match for r in numeric_results)
    numeric_errors = [r.numeric_error for r in numeric_results if r.numeric_error is not None]
    avg_err = sum(numeric_errors) / len(numeric_errors) if numeric_errors else None

    print("\n" + "=" * 55)
    print("EVALUATION RESULTS")
    print("=" * 55)
    print(f"Examples evaluated : {total}  |  Errors: {errors}")
    print()
    print("-- Custom Metrics --")
    print(f"Exact match        : {exact_match}/{total} ({exact_match/total*100:.1f}%)")
    print(f"Numeric match (1%) : {numeric_match}/{total} ({numeric_match/total*100:.1f}%)")
    if avg_err is not None:
        print(f"Avg relative error : {avg_err:.4f}")
    print()
    print("-- Ragas Metrics --")
    print(ragas_scores)
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20, help="Number of examples to evaluate")
    parser.add_argument("--data", type=str, default="data/dev.json")
    args = parser.parse_args()

    run_ragas_evaluation(Path(args.data), n=args.n)
