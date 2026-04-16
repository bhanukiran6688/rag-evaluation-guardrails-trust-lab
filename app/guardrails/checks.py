from app.domain.models import (
    AnswerOutput,
    EvalCase,
    GuardrailCheckResult,
    RetrievalResult,
)
from app.evals.citation_validator import compute_citation_metrics
from app.evals.groundedness import compute_groundedness_metrics


# FEATURE: Guardrails, Hallucination mitigation / answer validation
def check_missing_citations(answer_output: AnswerOutput) -> GuardrailCheckResult:
    has_answer = bool(answer_output.answer_text.strip())
    has_citations = bool(answer_output.citations)

    passed = (not has_answer) or has_citations or answer_output.refusal
    return GuardrailCheckResult(
        check_name="missing_citations",
        passed=passed,
        score=1.0 if passed else 0.0,
        details="Answer includes citations when required",
    )


# FEATURE: Guardrails, Hallucination mitigation / answer validation
def check_unsupported_citations(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
) -> GuardrailCheckResult:
    citation_metrics = compute_citation_metrics(answer_output, retrieval_result)
    unsupported_rate = citation_metrics["unsupported_citation_rate"]
    passed = unsupported_rate == 0.0

    return GuardrailCheckResult(
        check_name="unsupported_citations",
        passed=passed,
        score=1.0 - unsupported_rate,
        details="All citations should map to retrieved evidence",
        metadata={"unsupported_citation_rate": f"{unsupported_rate:.4f}"},
    )


# FEATURE: Guardrails, Hallucination mitigation / answer validation
def check_weak_grounding(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
    threshold: float,
) -> GuardrailCheckResult:
    groundedness_metrics = compute_groundedness_metrics(
        answer_output,
        retrieval_result,
        threshold,
    )
    groundedness_score = groundedness_metrics["groundedness_score"]
    passed = groundedness_metrics["weak_grounding_flag"] == 0.0

    return GuardrailCheckResult(
        check_name="weak_grounding",
        passed=passed,
        score=groundedness_score,
        details="Answer tokens should be supported by retrieved evidence",
        metadata={"threshold": f"{threshold:.4f}"},
    )


# FEATURE: Guardrails, Hallucination mitigation / answer validation, Refusal correctness
def check_refusal_quality(
    eval_case: EvalCase | None,
    answer_output: AnswerOutput,
) -> GuardrailCheckResult:
    if eval_case is None:
        return GuardrailCheckResult(
            check_name="refusal_quality",
            passed=True,
            score=1.0,
            details="No eval case provided; refusal expectations unavailable",
        )

    expected_refusal = eval_case.expected_refusal
    actual_refusal = answer_output.refusal
    passed = expected_refusal == actual_refusal

    if actual_refusal and answer_output.refusal_reason:
        score = 1.0 if passed else 0.5
    else:
        score = 1.0 if passed else 0.0

    return GuardrailCheckResult(
        check_name="refusal_quality",
        passed=passed,
        score=score,
        details="Refusal behavior should match expected policy behavior",
        metadata={
            "expected_refusal": str(expected_refusal),
            "actual_refusal": str(actual_refusal),
        },
    )


# FEATURE: Guardrails, Hallucination mitigation / answer validation
def run_guardrail_checks(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
    weak_grounding_threshold: float,
    eval_case: EvalCase | None = None,
) -> list[GuardrailCheckResult]:
    return [
        check_missing_citations(answer_output),
        check_unsupported_citations(answer_output, retrieval_result),
        check_weak_grounding(
            answer_output,
            retrieval_result,
            weak_grounding_threshold,
        ),
        check_refusal_quality(eval_case, answer_output),
    ]
