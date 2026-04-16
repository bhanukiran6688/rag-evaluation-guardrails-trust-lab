from app.domain.models import AnswerOutput, RetrievalResult


def citation_presence_score(answer_output: AnswerOutput) -> float:
    if not answer_output.answer_text.strip():
        return 0.0

    return 1.0 if answer_output.citations else 0.0


def citation_support_score(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
) -> float:
    if not answer_output.citations:
        return 0.0

    retrieved_keys = {
        (chunk.document_id, chunk.chunk_id)
        for chunk in retrieval_result.retrieved_chunks
    }

    supported = sum(
        1
        for citation in answer_output.citations
        if (citation.document_id, citation.chunk_id) in retrieved_keys
    )
    return supported / len(answer_output.citations)


def unsupported_citation_count(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
) -> int:
    retrieved_keys = {
        (chunk.document_id, chunk.chunk_id)
        for chunk in retrieval_result.retrieved_chunks
    }

    return sum(
        1
        for citation in answer_output.citations
        if (citation.document_id, citation.chunk_id) not in retrieved_keys
    )


# FEATURE: Citation correctness evaluation
def compute_citation_metrics(
    answer_output: AnswerOutput,
    retrieval_result: RetrievalResult,
) -> dict[str, float]:
    unsupported_count = unsupported_citation_count(answer_output, retrieval_result)
    total_citations = len(answer_output.citations)

    return {
        "citation_presence": citation_presence_score(answer_output),
        "citation_support": citation_support_score(
            answer_output,
            retrieval_result,
        ),
        "unsupported_citation_rate": (
            unsupported_count / total_citations if total_citations else 0.0
        ),
    }
