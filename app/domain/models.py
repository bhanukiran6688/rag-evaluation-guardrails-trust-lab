from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChunkReference(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    rank: int = Field(ge=1)
    score: float | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


class Citation(BaseModel):
    citation_id: str
    document_id: str
    chunk_id: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    quote: str | None = None

    model_config = ConfigDict(extra="forbid")


class ExpectedEvidence(BaseModel):
    document_id: str
    chunk_id: str | None = None
    required: bool = True
    notes: str | None = None

    model_config = ConfigDict(extra="forbid")


class RetrievalResult(BaseModel):
    query: str
    retrieved_chunks: list[ChunkReference] = Field(default_factory=list)
    expected_evidence: list[ExpectedEvidence] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")


class AnswerOutput(BaseModel):
    answer_text: str
    citations: list[Citation] = Field(default_factory=list)
    refusal: bool = False
    refusal_reason: str | None = None

    model_config = ConfigDict(extra="forbid")


class EvalCase(BaseModel):
    case_id: str
    prompt: str
    expected_answer: str | None = None
    expected_refusal: bool = False
    expected_evidence: list[ExpectedEvidence] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


# FEATURE: Guardrails, Hallucination mitigation / answer validation
class GuardrailCheckResult(BaseModel):
    check_name: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    details: str
    metadata: dict[str, str] = Field(default_factory=dict)

    model_config = ConfigDict(extra="forbid")


# FEATURE: Guardrails, Hallucination mitigation / answer validation
class GuardrailReport(BaseModel):
    overall_passed: bool
    checks: list[GuardrailCheckResult] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")


# FEATURE: Offline evaluation, Citation correctness evaluation,
# FEATURE: Groundedness / faithfulness checks, Refusal correctness
class EvalResult(BaseModel):
    case_id: str
    retrieval_result: RetrievalResult
    answer_output: AnswerOutput
    guardrail_report: GuardrailReport | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    model_config = ConfigDict(extra="forbid")


# FEATURE: Regression-style evaluation workflow
class RegressionDelta(BaseModel):
    metric_name: str
    baseline_value: float
    candidate_value: float
    delta: float

    model_config = ConfigDict(extra="forbid")


# FEATURE: Regression-style evaluation workflow
class RegressionCaseComparison(BaseModel):
    case_id: str
    baseline_metrics: dict[str, float] = Field(default_factory=dict)
    candidate_metrics: dict[str, float] = Field(default_factory=dict)
    deltas: list[RegressionDelta] = Field(default_factory=list)
    regression_detected: bool = False

    model_config = ConfigDict(extra="forbid")


# FEATURE: Regression-style evaluation workflow
class RegressionReport(BaseModel):
    comparison_label: str
    baseline_run_id: str
    candidate_run_id: str
    case_comparisons: list[RegressionCaseComparison] = Field(default_factory=list)
    summary_metrics: dict[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    model_config = ConfigDict(extra="forbid")


class AgentDecisionEvaluation(BaseModel):
    case_id: str
    expected_action: Literal[
        "answer",
        "retrieve_more",
        "refuse",
        "ask_clarification",
    ]
    actual_action: Literal[
        "answer",
        "retrieve_more",
        "refuse",
        "ask_clarification",
    ]
    matched: bool
    rationale: str

    model_config = ConfigDict(extra="forbid")
    