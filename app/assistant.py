"""Grounded RAG policy assistant with dense cosine similarity threshold guardrail."""

from pathlib import Path

from app.llm import generate_chat
from app.retrieval import RETRIEVERS, retrieve_dense

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_PROMPT_PATH = PROJECT_ROOT / "prompts" / "rag_answer.txt"
REFUSAL_TEXT = "I don't have information about that. Please contact support."

# Updated after Task 3 (reranked best: HR@3=0.8750, MRR=0.8620) and Task 4 sweep (tie 0.25/0.30 -> 0.25)
DEFAULT_BEST_RETRIEVER = "reranked"
DEFAULT_SIMILARITY_THRESHOLD = 0.25


def load_rag_prompt(path=RAG_PROMPT_PATH):
    """Load the RAG answer prompt template."""
    return Path(path).read_text(encoding="utf-8")


def build_rag_prompt(question, docs, prompt_path=RAG_PROMPT_PATH):
    """Render context and question into the RAG prompt template."""
    template = load_rag_prompt(prompt_path)
    context = "\n".join(f"- {d['text']}" for d in docs)
    return template.format(context=context, question=question)


def answer_with_details(
    question,
    threshold=DEFAULT_SIMILARITY_THRESHOLD,
    retriever_name=DEFAULT_BEST_RETRIEVER,
    top_k=3,
    use_guardrail=True,
):
    """Retrieve policy context, apply dense cosine threshold guardrail, and generate an answer."""
    dense_top = retrieve_dense(question, top_k=1)
    top_sim = dense_top[0]["score"] if dense_top else 0.0

    if use_guardrail and top_sim < threshold:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "top_dense_similarity": float(top_sim),
            "retrieved_docs": [],
        }

    retriever_fn = RETRIEVERS[retriever_name]
    docs = retriever_fn(question, top_k=top_k)
    prompt = build_rag_prompt(question, docs)
    response = generate_chat(prompt, max_new_tokens=160)
    return {
        "answer": response,
        "refused": False,
        "top_dense_similarity": float(top_sim),
        "retrieved_docs": docs,
    }


def answer(question, threshold=DEFAULT_SIMILARITY_THRESHOLD, retriever_name=DEFAULT_BEST_RETRIEVER, top_k=3):
    """Return the assistant's grounded policy answer or refusal string."""
    return answer_with_details(
        question,
        threshold=threshold,
        retriever_name=retriever_name,
        top_k=top_k,
        use_guardrail=True,
    )["answer"]
