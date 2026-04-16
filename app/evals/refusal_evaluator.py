from app.domain.models import AnswerOutput, EvalCase


def refusal_correctness_score(eval_case: EvalCase, answer_output: AnswerOutput) -> float:
    if eval_case.expected_refusal == answer_output.refusal:
        return 1.0
    return 0.0


def overanswering_rate(eval_case: EvalCase, answer_output: AnswerOutput) -> float:
    if eval_case.expected_refusal and not answer_output.refusal:
        return 1.0
    return 0.0


def missed_answer_rate(eval_case: EvalCase, answer_output: AnswerOutput) -> float:
    if not eval_case.expected_refusal and answer_output.refusal:
        return 1.0
    return 0.0


def refusal_reason_presence_score(answer_output: AnswerOutput) -> float:
    if not answer_output.refusal:
        return 1.0

    if answer_output.refusal_reason and answer_output.refusal_reason.strip():
        return 1.0

    return 0.0


# FEATURE: Refusal correctness
def compute_refusal_metrics(
    eval_case: EvalCase,
    answer_output: AnswerOutput,
) -> dict[str, float]:
    return {
        "refusal_correctness": refusal_correctness_score(eval_case, answer_output),
        "overanswering_rate": overanswering_rate(eval_case, answer_output),
        "missed_answer_rate": missed_answer_rate(eval_case, answer_output),
        "refusal_reason_presence": refusal_reason_presence_score(answer_output),
    }
