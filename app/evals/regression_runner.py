from app.domain.models import (
    EvalResult,
    RegressionCaseComparison,
    RegressionDelta,
    RegressionReport,
)


def _build_case_index(results: list[EvalResult]) -> dict[str, EvalResult]:
    return {result.case_id: result for result in results}


def _metric_delta(
    metric_name: str,
    baseline_value: float,
    candidate_value: float,
) -> RegressionDelta:
    return RegressionDelta(
        metric_name=metric_name,
        baseline_value=baseline_value,
        candidate_value=candidate_value,
        delta=candidate_value - baseline_value,
    )


# FEATURE: Regression-style evaluation workflow
def compare_eval_runs(
    baseline_results: list[EvalResult],
    candidate_results: list[EvalResult],
    baseline_run_id: str,
    candidate_run_id: str,
    comparison_label: str = "baseline_vs_candidate",
) -> RegressionReport:
    baseline_index = _build_case_index(baseline_results)
    candidate_index = _build_case_index(candidate_results)

    case_comparisons: list[RegressionCaseComparison] = []
    all_metric_names: set[str] = set()

    for case_id, baseline_result in baseline_index.items():
        candidate_result = candidate_index.get(case_id)
        if candidate_result is None:
            continue

        metric_names = set(baseline_result.metrics) | set(candidate_result.metrics)
        all_metric_names.update(metric_names)

        deltas = []
        regression_detected = False

        for metric_name in sorted(metric_names):
            baseline_value = baseline_result.metrics.get(metric_name, 0.0)
            candidate_value = candidate_result.metrics.get(metric_name, 0.0)
            delta = _metric_delta(metric_name, baseline_value, candidate_value)
            deltas.append(delta)

            if candidate_value < baseline_value:
                regression_detected = True

        case_comparisons.append(
            RegressionCaseComparison(
                case_id=case_id,
                baseline_metrics=baseline_result.metrics,
                candidate_metrics=candidate_result.metrics,
                deltas=deltas,
                regression_detected=regression_detected,
            )
        )

    summary_metrics: dict[str, float] = {}
    for metric_name in sorted(all_metric_names):
        baseline_values = [
            result.metrics[metric_name]
            for result in baseline_results
            if metric_name in result.metrics
        ]
        candidate_values = [
            result.metrics[metric_name]
            for result in candidate_results
            if metric_name in result.metrics
        ]

        if baseline_values and candidate_values:
            baseline_avg = sum(baseline_values) / len(baseline_values)
            candidate_avg = sum(candidate_values) / len(candidate_values)
            summary_metrics[f"{metric_name}_delta_avg"] = candidate_avg - baseline_avg

    return RegressionReport(
        comparison_label=comparison_label,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        case_comparisons=case_comparisons,
        summary_metrics=summary_metrics,
    )


# FEATURE: Regression-style evaluation workflow
def summarize_regression_report(report: RegressionReport) -> dict[str, float | int]:
    compared_cases = len(report.case_comparisons)
    regressed_cases = sum(
        1 for comparison in report.case_comparisons if comparison.regression_detected
    )

    return {
        "compared_cases": compared_cases,
        "regressed_cases": regressed_cases,
        "regression_rate": (
            regressed_cases / compared_cases if compared_cases else 0.0
        ),
    }
