from app.domain.models import AnswerOutput, EvalCase, GuardrailReport, RetrievalResult
from app.guardrails.checks import run_guardrail_checks


# FEATURE: Guardrails, Hallucination mitigation / answer validation
def build_guardrail_report(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
    weak_grounding_threshold: float,
    eval_case: EvalCase | None = None,
) -> GuardrailReport:
    checks = run_guardrail_checks(
        answer_output=answer_output,
        retrieval_result=retrieval_result,
        weak_grounding_threshold=weak_grounding_threshold,
        eval_case=eval_case,
    )

    return GuardrailReport(
        overall_passed=all(check.passed for check in checks),
        checks=checks,
    )
