from app.domain.models import RetrievalResult


def missing_expected_evidence(retrieval_result: RetrievalResult) -> list[str]:
    retrieved_keys = {
        (chunk.document_id, chunk.chunk_id)
        for chunk in retrieval_result.retrieved_chunks
    }

    missing = []
    for evidence in retrieval_result.expected_evidence:
        key = (evidence.document_id, evidence.chunk_id)
        if key not in retrieved_keys:
            missing.append(
                f"{evidence.document_id}:{evidence.chunk_id or 'unknown_chunk'}"
            )
    return missing


def first_relevant_rank(retrieval_result: RetrievalResult) -> int | None:
    expected_keys = {
        (evidence.document_id, evidence.chunk_id)
        for evidence in retrieval_result.expected_evidence
    }

    for index, chunk in enumerate(retrieval_result.retrieved_chunks, start=1):
        if (chunk.document_id, chunk.chunk_id) in expected_keys:
            return index

    return None


# FEATURE: Retrieval diagnostics
def compute_retrieval_diagnostics(
    retrieval_result: RetrievalResult,
) -> dict[str, int | float]:
    missing = missing_expected_evidence(retrieval_result)
    first_rank = first_relevant_rank(retrieval_result)

    return {
        "missing_expected_evidence_count": len(missing),
        "first_relevant_rank": float(first_rank) if first_rank is not None else -1.0,
        "retrieved_chunk_count": float(len(retrieval_result.retrieved_chunks)),
        "expected_evidence_count": float(len(retrieval_result.expected_evidence)),
    }
