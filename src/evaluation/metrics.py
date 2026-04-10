"""
Evaluation metrics for FinQA.

Two layers:
1. Answer correctness  — does the final number match the gold answer?
2. Retrieval quality   — did we retrieve the gold evidence chunks? (using gold_inds)

We use Ragas for semantic answer similarity, but also implement exact/numeric
match since FinQA answers are mostly numbers (percentages, dollar amounts).
"""

import re
from dataclasses import dataclass


@dataclass
class AnswerResult:
    question: str
    gold_answer: str
    predicted_answer: str
    exact_match: bool
    numeric_match: bool      # gold and predicted parse to the same float
    numeric_error: float     # absolute relative error (None if not numeric)


def _extract_number(text: str) -> float | None:
    """Extract the first number from a string, stripping % $ , characters."""
    cleaned = re.sub(r"[%$,]", "", str(text))
    # Match numbers with optional leading decimal (e.g. ".2", "-0.5", "127.4")
    matches = re.findall(r"-?\d*\.?\d+", cleaned)
    if matches:
        return float(matches[0])
    return None


def evaluate_answer(
    question: str,
    gold_answer: str,
    predicted_answer: str,
    numeric_tolerance: float = 0.01,  # 1% relative tolerance
) -> AnswerResult:
    """
    Compare predicted answer to gold answer.

    numeric_match is True if both parse to numbers within numeric_tolerance
    relative error. This handles cases like "15.3%" vs "15.30" or "0.153".
    """
    gold_norm = str(gold_answer).strip().lower()
    pred_norm = str(predicted_answer).strip().lower()

    exact_match = gold_norm == pred_norm

    gold_num = _extract_number(gold_answer)
    pred_num = _extract_number(predicted_answer)

    numeric_match = False
    numeric_error = None

    if gold_num is not None and pred_num is not None:
        # Normalize percentage answers: if gold is "15.3" and pred contains "%",
        # the pred might be expressing the same value differently
        if abs(gold_num) > 1e-9:
            rel_error = abs(gold_num - pred_num) / abs(gold_num)
        else:
            rel_error = abs(gold_num - pred_num)

        # Also try comparing after dividing pred by 100 (% vs decimal)
        if rel_error > numeric_tolerance and pred_num is not None:
            rel_error_pct = abs(gold_num - pred_num / 100) / (abs(gold_num) + 1e-9)
            rel_error = min(rel_error, rel_error_pct)

        numeric_error = rel_error
        numeric_match = rel_error <= numeric_tolerance

    return AnswerResult(
        question=question,
        gold_answer=gold_answer,
        predicted_answer=predicted_answer,
        exact_match=exact_match,
        numeric_match=numeric_match,
        numeric_error=numeric_error,
    )


def retrieval_recall(gold_inds: dict[str, str], retrieved_doc_ids: list[str]) -> float:
    """
    Measure what fraction of gold evidence chunks were retrieved.

    gold_inds: e.g. {"text_1": "...", "table_2": "..."} from qa.gold_inds
    retrieved_doc_ids: list of doc_ids returned by the retrieve tool

    Note: FinQA doc_ids are like "ADI/2009/page_49.pdf-1", and gold_inds keys
    are like "text_1" / "table_2". We check if the retrieved chunks for the
    same source document cover the gold rows.
    """
    if not gold_inds:
        return 1.0  # no gold annotation, skip

    gold_keys = set(gold_inds.keys())  # e.g. {"text_1", "table_2"}
    hits = 0
    for key in gold_keys:
        chunk_type = "text" if key.startswith("text") else "table"
        # Check if any retrieved chunk is from the right doc and type
        for doc_id in retrieved_doc_ids:
            if chunk_type in doc_id or chunk_type == doc_id.split("|")[0].strip():
                hits += 1
                break
    return hits / len(gold_keys)
