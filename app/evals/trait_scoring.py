from app.domain.models import AnswerOutput, EvalCase, RetrievalResult
from app.utils.text import token_set


def correctness_score(eval_case: EvalCase, answer_output: AnswerOutput) -> float:
    if not eval_case.expected_answer:
        return 0.0

    expected_tokens = token_set(eval_case.expected_answer)
    answer_tokens = token_set(answer_output.answer_text)

    if not expected_tokens:
        return 0.0

    overlap = expected_tokens.intersection(answer_tokens)
    return len(overlap) / len(expected_tokens)


def completeness_score(eval_case: EvalCase, answer_output: AnswerOutput) -> float:
    if not eval_case.expected_answer:
        return 0.0

    expected_tokens = token_set(eval_case.expected_answer)
    answer_tokens = token_set(answer_output.answer_text)

    if not expected_tokens:
        return 0.0

    matched = expected_tokens.intersection(answer_tokens)
    return len(matched) / len(expected_tokens)


def concision_score(
    answer_output: AnswerOutput,
    max_reasonable_tokens: int = 180,
) -> float:
    token_count = len(answer_output.answer_text.split())
    if token_count == 0:
        return 0.0

    if token_count <= max_reasonable_tokens:
        return 1.0

    overflow = token_count - max_reasonable_tokens
    penalty = overflow / max_reasonable_tokens
    return max(0.0, 1.0 - penalty)


def usefulness_score(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
) -> float:
    if not answer_output.answer_text.strip():
        return 0.0

    has_citations = 1.0 if answer_output.citations else 0.0
    has_retrieval_support = 1.0 if retrieval_result.retrieved_chunks else 0.0
    nontrivial_length = 1.0 if len(answer_output.answer_text.split()) >= 20 else 0.5

    return (has_citations + has_retrieval_support + nontrivial_length) / 3.0


# FEATURE: Answer quality scoring / practical answer traits
def compute_trait_scores(
    eval_case: EvalCase,
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
) -> dict[str, float]:
    return {
        "correctness": correctness_score(eval_case, answer_output),
        "completeness": completeness_score(eval_case, answer_output),
        "concision": concision_score(answer_output),
        "usefulness": usefulness_score(answer_output, retrieval_result),
    }
