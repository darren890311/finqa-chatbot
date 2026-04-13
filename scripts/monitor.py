"""
Periodic monitoring script for the FinQA agent.

Runs evaluation on a fixed held-out slice of the dev set and appends results
to monitoring_log.jsonl. Run this on a schedule (e.g. weekly) to detect
performance drift after model updates, prompt changes, or data changes.

Usage:
    PYTHONPATH=. poetry run python scripts/monitor.py
    PYTHONPATH=. poetry run python scripts/monitor.py --n 30 --slice 50

Drift is flagged when the latest numeric_match drops more than DRIFT_THRESHOLD
below the historical baseline (mean of all prior runs).

Output:
    monitoring_log.jsonl  — one JSON record per run, appended
    Console summary       — current scores + drift alert if triggered
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage

from src.agent.graph import get_graph
from src.evaluation.metrics import _extract_number, evaluate_answer

LOG_PATH = Path("monitoring_log.jsonl")
DRIFT_THRESHOLD = 0.10  # alert if numeric_match drops >10 pp vs historical mean


def run_monitoring(data_path: Path, n: int = 30, slice_start: int = 50) -> dict:
    """
    Evaluate n examples starting at slice_start in the dev set.

    Using a fixed slice (not the first N) avoids overlap with the examples
    used during development, giving a cleaner drift signal.
    """
    with open(data_path) as f:
        all_examples = json.load(f)

    examples = all_examples[slice_start: slice_start + n]
    if not examples:
        raise ValueError(f"No examples found at slice [{slice_start}:{slice_start+n}]")

    graph = get_graph()
    results = []
    errors = 0

    print(f"Monitoring run: {n} examples (dev[{slice_start}:{slice_start+n}])\n")

    for i, ex in enumerate(examples):
        raw_question = ex["qa"]["question"]
        gold = ex["qa"]["answer"]

        doc_parts = ex.get("id", "").split("/")
        ticker = doc_parts[0] if len(doc_parts) >= 1 else ""
        year = doc_parts[1] if len(doc_parts) >= 2 else ""
        question = f"[Source document: {ticker} {year} 10-K] {raw_question}" if (ticker and year) else raw_question

        try:
            state = {"messages": [HumanMessage(content=question)]}
            output = graph.invoke(state)
            predicted = output["messages"][-1].content

            first_line = predicted.strip().split("\n")[0]
            predicted_short = first_line if _extract_number(first_line) is not None else predicted.strip()

            result = evaluate_answer(question, gold, predicted_short)
            results.append(result)

            status = "✓" if result.numeric_match else "✗"
            print(f"  [{i+1}/{n}] {status} gold={gold} | pred={predicted_short[:60]}")

        except Exception as e:
            print(f"  [{i+1}/{n}] ERROR: {e}")
            errors += 1

    total = len(results)
    if total == 0:
        print("No results — all examples errored.")
        return {}

    numeric_match = sum(r.numeric_match for r in results)
    exact_match = sum(r.exact_match for r in results)
    numeric_errors = [r.numeric_error for r in results if r.numeric_error is not None]
    avg_err = sum(numeric_errors) / len(numeric_errors) if numeric_errors else None

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n": total,
        "errors": errors,
        "slice_start": slice_start,
        "numeric_match": round(numeric_match / total, 4),
        "exact_match": round(exact_match / total, 4),
        "avg_relative_error": round(avg_err, 4) if avg_err is not None else None,
    }

    return record


def check_drift(current: dict) -> None:
    """Compare current run against historical baseline and flag regressions."""
    if not LOG_PATH.exists():
        print("  (No prior runs to compare against — this is the baseline.)")
        return

    history = []
    with open(LOG_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                history.append(json.loads(line))

    if not history:
        return

    past_scores = [h["numeric_match"] for h in history if "numeric_match" in h]
    if not past_scores:
        return

    baseline = sum(past_scores) / len(past_scores)
    current_score = current["numeric_match"]
    drop = baseline - current_score

    print(f"\n  Historical baseline (n={len(past_scores)} runs): {baseline:.1%}")
    print(f"  Current run:                                  {current_score:.1%}")

    if drop > DRIFT_THRESHOLD:
        print(f"\n  ⚠  DRIFT ALERT: numeric_match dropped {drop:.1%} below baseline.")
        print(f"     Investigate: prompt changes, model updates, data distribution shift.")
    else:
        print(f"  ✓  No drift detected (change: {drop:+.1%}, threshold: ±{DRIFT_THRESHOLD:.0%})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30, help="Number of examples to evaluate")
    parser.add_argument("--slice", type=int, default=50, help="Start index in dev.json (avoids dev overlap)")
    parser.add_argument("--data", type=str, default="data/dev.json")
    args = parser.parse_args()

    record = run_monitoring(Path(args.data), n=args.n, slice_start=args.slice)
    if not record:
        return

    print(f"\n{'='*50}")
    print("MONITORING SUMMARY")
    print(f"{'='*50}")
    print(f"Timestamp          : {record['timestamp']}")
    print(f"Examples evaluated : {record['n']}  |  Errors: {record['errors']}")
    print(f"Numeric match      : {record['numeric_match']:.1%}")
    print(f"Exact match        : {record['exact_match']:.1%}")
    if record["avg_relative_error"] is not None:
        print(f"Avg relative error : {record['avg_relative_error']:.4f}")

    check_drift(record)

    # Append to log
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\n  Logged to {LOG_PATH}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
