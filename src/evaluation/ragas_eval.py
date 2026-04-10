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
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections.faithfulness import Faithfulness
from ragas.metrics.collections.factual_correctness import FactualCorrectness

from langchain_core.messages import HumanMessage, ToolMessage

from src.agent.graph import get_graph
from src.evaluation.metrics import evaluate_answer


def _extract_contexts(messages: list) -> list[str]:
    """Pull the text content out of all ToolMessages (retrieve calls)."""
    contexts = []
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name == "retrieve":
            contexts.append(str(msg.content))
    return contexts if contexts else [""]


async def _score_sample(
    faithfulness_metric: Faithfulness,
    correctness_metric: FactualCorrectness,
    question: str,
    predicted: str,
    contexts: list[str],
    reference: str,
) -> tuple[float, float]:
    """Score a single sample with Faithfulness and FactualCorrectness."""
    faith_task = faithfulness_metric.ascore(
        user_input=question,
        response=predicted,
        retrieved_contexts=contexts,
    )
    corr_task = correctness_metric.ascore(
        response=predicted,
        reference=reference,
    )
    faith_result, corr_result = await asyncio.gather(faith_task, corr_task)
    return faith_result.value, corr_result.value


def run_ragas_evaluation(data_path: Path, n: int = 20) -> None:
    with open(data_path) as f:
        examples = json.load(f)
    examples = examples[:n]

    graph = get_graph()

    async_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    llm = llm_factory("gpt-4o-mini", client=async_client)

    faithfulness_metric = Faithfulness(llm=llm)
    correctness_metric = FactualCorrectness(llm=llm)

    numeric_results = []
    ragas_faith_scores: list[float] = []
    ragas_corr_scores: list[float] = []
    errors = 0

    print(f"Running agent on {n} examples...\n")

    for i, ex in enumerate(examples):
        raw_question = ex["qa"]["question"]
        gold = ex["qa"]["answer"]

        # Inject company/year context so the agent can ground retrieval to the
        # correct filing. FinQA questions are document-specific and often omit
        # the company name.
        doc_parts = ex.get("id", "").split("/")
        ticker = doc_parts[0] if len(doc_parts) >= 1 else ""
        year = doc_parts[1] if len(doc_parts) >= 2 else ""
        if ticker and year:
            question = f"[Source document: {ticker} {year} 10-K] {raw_question}"
        else:
            question = raw_question

        print(f"[{i+1}/{n}] {raw_question[:80]}")

        try:
            state = {"messages": [HumanMessage(content=question)]}
            output = graph.invoke(state)

            predicted = output["messages"][-1].content
            contexts = _extract_contexts(output["messages"])

            # Use first line if it contains a parseable number, otherwise use
            # the full response (agent sometimes puts the number mid-paragraph)
            from src.evaluation.metrics import _extract_number
            first_line = predicted.strip().split("\n")[0]
            predicted_short = first_line if _extract_number(first_line) is not None else predicted.strip()

            # Numeric match (fast, no LLM)
            result = evaluate_answer(question, gold, predicted_short)
            numeric_results.append(result)

            status = "✓" if result.numeric_match else "✗"
            print(f"  {status} gold={gold} | pred={predicted_short[:60]}")

            # Ragas scores (async, one sample at a time to avoid rate limits)
            faith_score, corr_score = asyncio.run(
                _score_sample(
                    faithfulness_metric,
                    correctness_metric,
                    question,
                    predicted,
                    contexts,
                    str(gold),
                )
            )
            ragas_faith_scores.append(faith_score)
            ragas_corr_scores.append(corr_score)
            print(f"  ragas: faithfulness={faith_score:.2f}  factual_correctness={corr_score:.2f}")

        except Exception as e:
            print(f"  ERROR: {e}")
            errors += 1

    # --- Summary ---
    total = len(numeric_results)
    numeric_match = sum(r.numeric_match for r in numeric_results)
    exact_match = sum(r.exact_match for r in numeric_results)
    numeric_errors = [r.numeric_error for r in numeric_results if r.numeric_error is not None]
    avg_err = sum(numeric_errors) / len(numeric_errors) if numeric_errors else None

    avg_faith = sum(ragas_faith_scores) / len(ragas_faith_scores) if ragas_faith_scores else None
    avg_corr = sum(ragas_corr_scores) / len(ragas_corr_scores) if ragas_corr_scores else None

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
    if avg_faith is not None:
        print(f"Faithfulness       : {avg_faith:.4f}")
    if avg_corr is not None:
        print(f"Factual Correctness: {avg_corr:.4f}")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20, help="Number of examples to evaluate")
    parser.add_argument("--data", type=str, default="data/dev.json")
    args = parser.parse_args()

    run_ragas_evaluation(Path(args.data), n=args.n)
