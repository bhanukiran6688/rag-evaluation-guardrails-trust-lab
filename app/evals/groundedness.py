from collections import Counter

from app.domain.models import AnswerOutput, RetrievalResult
from app.utils.text import tokenize


def evidence_coverage_score(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
) -> float:
    answer_tokens = set(tokenize(answer_output.answer_text))
    if not answer_tokens:
        return 0.0

    evidence_text = " ".join(chunk.text for chunk in retrieval_result.retrieved_chunks)
    evidence_tokens = set(tokenize(evidence_text))
    if not evidence_tokens:
        return 0.0

    overlap = answer_tokens.intersection(evidence_tokens)
    return len(overlap) / len(answer_tokens)


def answer_groundedness_score(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
) -> float:
    answer_counts = Counter(tokenize(answer_output.answer_text))
    if not answer_counts:
        return 0.0

    evidence_counts = Counter()
    for chunk in retrieval_result.retrieved_chunks:
        evidence_counts.update(tokenize(chunk.text))

    if not evidence_counts:
        return 0.0

    supported_terms = sum(
        count
        for token, count in answer_counts.items()
        if evidence_counts.get(token, 0) > 0
    )
    total_terms = sum(answer_counts.values())
    return supported_terms / total_terms if total_terms else 0.0


def weak_grounding_flag(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
    threshold: float,
) -> bool:
    return answer_groundedness_score(answer_output, retrieval_result) < threshold


# FEATURE: Groundedness / faithfulness checks
def compute_groundedness_metrics(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
    threshold: float,
) -> dict[str, float]:
    coverage = evidence_coverage_score(answer_output, retrieval_result)
    groundedness = answer_groundedness_score(answer_output, retrieval_result)

    return {
        "evidence_coverage": coverage,
        "groundedness_score": groundedness,
        "weak_grounding_flag": 1.0 if groundedness < threshold else 0.0,
    }