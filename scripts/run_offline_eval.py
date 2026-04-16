from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.domain.models import AnswerOutput, RetrievalResult
from app.evals.offline_runner import evaluate_case
from app.utils.io import load_eval_cases, write_json

logger = get_logger(__name__)


# FEATURE: Offline evaluation
def main() -> None:
    settings = get_settings()
    configure_logging(settings)

    dataset_path = settings.eval_data_dir / "sample_eval_cases.json"
    if not dataset_path.exists():
        logger.info("No offline dataset found at %s", dataset_path)
        return

    eval_cases = load_eval_cases(dataset_path)
    results = []

    for eval_case in eval_cases:
        retrieval_result = RetrievalResult(
            query=eval_case.prompt,
            retrieved_chunks=[],
            expected_evidence=eval_case.expected_evidence,
        )
        answer_output = AnswerOutput(
            answer_text=eval_case.expected_answer or "",
            citations=[],
            refusal=eval_case.expected_refusal,
            refusal_reason="Expected refusal" if eval_case.expected_refusal else None,
        )

        result = evaluate_case(eval_case, retrieval_result, answer_output, settings)
        results.append(result.model_dump(mode="json"))

    output_path = settings.output_dir / "offline_eval_results.json"
    write_json(output_path, results)
    logger.info("Wrote offline evaluation results to %s", output_path)


if __name__ == "__main__":
    main()