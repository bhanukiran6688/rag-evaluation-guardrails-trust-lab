from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.domain.models import EvalResult
from app.evals.regression_runner import compare_eval_runs
from app.utils.io import load_json_file, write_json

logger = get_logger(__name__)


# FEATURE: Regression-style evaluation workflow
def main() -> None:
    settings = get_settings()
    configure_logging(settings)

    baseline_path = settings.output_dir / "baseline_eval_results.json"
    candidate_path = settings.output_dir / "candidate_eval_results.json"

    if not baseline_path.exists() or not candidate_path.exists():
        logger.info(
            "Regression inputs missing. Expected %s and %s",
            baseline_path,
            candidate_path,
        )
        return

    baseline_results = [
        EvalResult.model_validate(item)
        for item in load_json_file(baseline_path)
    ]
    candidate_results = [
        EvalResult.model_validate(item)
        for item in load_json_file(candidate_path)
    ]

    report = compare_eval_runs(
        baseline_results=baseline_results,
        candidate_results=candidate_results,
        baseline_run_id="baseline",
        candidate_run_id="candidate",
    )

    output_path = settings.output_dir / "regression_report.json"
    write_json(output_path, report.model_dump(mode="json"))
    logger.info("Wrote regression report to %s", output_path)


if __name__ == "__main__":
    main()
    