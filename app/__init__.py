"""Support assistant modules for ticket triage, retrieval, and grounded QA."""

from app.assistant import REFUSAL_TEXT, answer, answer_with_details
from app.retrieval import (
    build_chroma_index,
    retrieve_bm25,
    retrieve_dense,
    retrieve_hybrid,
    retrieve_reranked,
)
from app.triage import ALLOWED_LABELS, classify_ticket

__all__ = [
    "ALLOWED_LABELS",
    "REFUSAL_TEXT",
    "answer",
    "answer_with_details",
    "build_chroma_index",
    "classify_ticket",
    "retrieve_bm25",
    "retrieve_dense",
    "retrieve_hybrid",
    "retrieve_reranked",
]
