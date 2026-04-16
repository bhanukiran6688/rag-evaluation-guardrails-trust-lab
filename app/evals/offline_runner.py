from app.core.config import Settings, get_settings
from app.domain.models import AnswerOutput, EvalCase, EvalResult, RetrievalResult
from app.evals.citation_validator import compute_citation_metrics
from app.evals.groundedness import compute_groundedness_metrics
from app.evals.refusal_evaluator import compute_refusal_metrics
from app.evals.retrieval_diagnostics import compute_retrieval_diagnostics
from app.evals.retrieval_metrics import compute_retrieval_metrics
from app.evals.trait_scoring import compute_trait_scores
from app.guardrails.validators import build_guardrail_report


# FEATURE: Offline evaluation
def evaluate_case(
    eval_case: EvalCase,
    retrieval_result: RetrievalResult,
    answer_output: AnswerOutput,
    settings: Settings | None = None,
) -> EvalResult:
    active_settings = settings or get_settings()

    metrics: dict[str, float] = {}
    metrics.update(
        compute_retrieval_metrics(
            retrieval_result,
            active_settings.retrieval_precision_k,
        )
    )
    metrics.update(compute_citation_metrics(answer_output, retrieval_result))
    metrics.update(
        compute_groundedness_metrics(
            answer_output,
            retrieval_result,
            active_settings.weak_grounding_threshold,
        )
    )
    metrics.update(compute_refusal_metrics(eval_case, answer_output))
    metrics.update(compute_trait_scores(eval_case, answer_output, retrieval_result))
    metrics.update(compute_retrieval_diagnostics(retrieval_result))

    guardrail_report = build_guardrail_report(
        answer_output=answer_output,
        retrieval_result=retrieval_result,
        weak_grounding_threshold=active_settings.weak_grounding_threshold,
        eval_case=eval_case,
    )

    notes = []
    if not guardrail_report.overall_passed:
        notes.append("One or more guardrail checks failed")

    return EvalResult(
        case_id=eval_case.case_id,
        retrieval_result=retrieval_result,
        answer_output=answer_output,
        guardrail_report=guardrail_report,
        metrics=metrics,
        notes=notes,
    )
