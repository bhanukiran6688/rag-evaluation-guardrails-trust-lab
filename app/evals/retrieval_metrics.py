from app.domain.models import RetrievalResult


def precision_at_k(retrieval_result: RetrievalResult, k: int) -> float:
    if k <= 0:
        raise ValueError("k must be greater than 0")

    top_k_chunks = retrieval_result.retrieved_chunks[:k]
    if not top_k_chunks:
        return 0.0

    expected_keys = {
        (evidence.document_id, evidence.chunk_id)
        for evidence in retrieval_result.expected_evidence
    }

    relevant_count = sum(
        1
        for chunk in top_k_chunks
        if (chunk.document_id, chunk.chunk_id) in expected_keys
    )
    return relevant_count / len(top_k_chunks)


def recall_at_k(retrieval_result: RetrievalResult, k: int) -> float:
    if k <= 0:
        raise ValueError("k must be greater than 0")

    expected_keys = {
        (evidence.document_id, evidence.chunk_id)
        for evidence in retrieval_result.expected_evidence
    }
    if not expected_keys:
        return 0.0

    top_k_keys = {
        (chunk.document_id, chunk.chunk_id)
        for chunk in retrieval_result.retrieved_chunks[:k]
    }
    matched = expected_keys.intersection(top_k_keys)
    return len(matched) / len(expected_keys)


def mean_reciprocal_rank(retrieval_result: RetrievalResult) -> float:
    expected_keys = {
        (evidence.document_id, evidence.chunk_id)
        for evidence in retrieval_result.expected_evidence
    }
    if not expected_keys:
        return 0.0

    for index, chunk in enumerate(retrieval_result.retrieved_chunks, start=1):
        if (chunk.document_id, chunk.chunk_id) in expected_keys:
            return 1.0 / index

    return 0.0


# FEATURE: Retrieval effectiveness evaluation
def compute_retrieval_metrics(retrieval_result: RetrievalResult, k: int) -> dict[str, float]:
    return {
        f"precision_at_{k}": precision_at_k(retrieval_result, k),
        f"recall_at_{k}": recall_at_k(retrieval_result, k),
        "mrr": mean_reciprocal_rank(retrieval_result),
    }
