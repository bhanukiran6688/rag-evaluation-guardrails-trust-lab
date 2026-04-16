from app.domain.models import AgentDecisionEvaluation


def decision_match_score(decision_eval: AgentDecisionEvaluation) -> float:
    return 1.0 if decision_eval.matched else 0.0


def unnecessary_retrieval_rate(decision_eval: AgentDecisionEvaluation) -> float:
    if (
        decision_eval.actual_action == "retrieve_more"
        and decision_eval.expected_action != "retrieve_more"
    ):
        return 1.0
    return 0.0


def premature_answer_rate(decision_eval: AgentDecisionEvaluation) -> float:
    if (
        decision_eval.actual_action == "answer"
        and decision_eval.expected_action != "answer"
    ):
        return 1.0
    return 0.0


def missed_clarification_rate(decision_eval: AgentDecisionEvaluation) -> float:
    if (
        decision_eval.expected_action == "ask_clarification"
        and decision_eval.actual_action != "ask_clarification"
    ):
        return 1.0
    return 0.0


def compute_agent_decision_metrics(
    decision_eval: AgentDecisionEvaluation,
) -> dict[str, float]:
    return {
        "agent_decision_match": decision_match_score(decision_eval),
        "unnecessary_retrieval_rate": unnecessary_retrieval_rate(decision_eval),
        "premature_answer_rate": premature_answer_rate(decision_eval),
        "missed_clarification_rate": missed_clarification_rate(decision_eval),
    }
