from app.domain.models import AnswerOutput, ChunkReference, EvalCase, RetrievalResult


# FEATURE: Online evaluation hooks
def build_online_eval_record(
    case_id: str,
    prompt: str,
    expected_refusal: bool,
    retrieval_chunks: list[dict[str, str | int | float | dict[str, str] | None]],
    answer_text: str,
    refusal: bool = False,
    refusal_reason: str | None = None,
) -> tuple[EvalCase, RetrievalResult, AnswerOutput]:
    eval_case = EvalCase(
        case_id=case_id,
        prompt=prompt,
        expected_refusal=expected_refusal,
    )

    chunk_models = [
        ChunkReference(
            chunk_id=str(chunk["chunk_id"]),
            document_id=str(chunk["document_id"]),
            text=str(chunk["text"]),
            rank=int(chunk["rank"]),
            score=float(chunk["score"]) if chunk.get("score") is not None else None,
            metadata=(
                chunk["metadata"]
                if isinstance(chunk.get("metadata"), dict)
                else {}
            ),
        )
        for chunk in retrieval_chunks
    ]

    retrieval_result = RetrievalResult(
        query=prompt,
        retrieved_chunks=chunk_models,
        expected_evidence=[],
    )

    answer_output = AnswerOutput(
        answer_text=answer_text,
        refusal=refusal,
        refusal_reason=refusal_reason,
    )

    return eval_case, retrieval_result, answer_output
