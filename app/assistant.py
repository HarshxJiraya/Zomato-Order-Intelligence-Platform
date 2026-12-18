"""Grounded RAG policy assistant with greeting handling, multilingual query normalization, and similarity guardrail."""

import os
from pathlib import Path
import re

from app.llm import _load_dotenv, generate_chat
from app.retrieval import RETRIEVERS, resolve_embedding_provider, retrieve_dense

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_PROMPT_PATH = PROJECT_ROOT / "prompts" / "rag_answer.txt"
REFUSAL_TEXT = "I don't have information about that. Please contact support."

DEFAULT_BEST_RETRIEVER = "hybrid"
DEFAULT_SIMILARITY_THRESHOLD = 0.25
DEFAULT_GEMINI_SIMILARITY_THRESHOLD = 0.695

GREETING_PHRASES = {
    "hi",
    "hii",
    "hiii",
    "hello",
    "helo",
    "hey",
    "heyy",
    "hola",
    "namaste",
    "namaskar",
    "good morning",
    "good afternoon",
    "good evening",
    "gm",
    "how are you",
    "kaise ho",
    "kya haal",
    "kya haal hai",
    "who are you",
    "aap kaun ho",
    "what can you do",
    "help",
    "help me",
    "madad",
    "thanks",
    "thank you",
    "thx",
    "ty",
    "shukriya",
    "dhanyawad",
    "ok",
    "okay",
    "bye",
    "goodbye",
}

HINGLISH_HINTS = {
    "mera",
    "meri",
    "mere",
    "mujhe",
    "mujhko",
    "chahiye",
    "kab",
    "kaise",
    "kya",
    "kyu",
    "kyun",
    "paisa",
    "paise",
    "wapas",
    "kat",
    "gaya",
    "gaye",
    "gayi",
    "nahi",
    "nhi",
    "hua",
    "hui",
    "milega",
    "milegi",
    "kar",
    "kiya",
    "krna",
    "karna",
    "sakta",
    "sakti",
    "batao",
    "bataye",
    "bhai",
    "yaar",
    "aaya",
    "aayega",
    "pehle",
    "baad",
    "bahut",
    "khana",
    "khane",
    "abhi",
    "tak",
}


def resolve_best_retriever() -> str:
    """Resolve default retriever strategy from RAG_RETRIEVER or active embedding provider."""
    _load_dotenv()
    configured = os.environ.get("RAG_RETRIEVER", "auto").strip().lower()
    if configured != "auto":
        if configured not in RETRIEVERS:
            raise ValueError(f"Unsupported RAG_RETRIEVER: {configured!r}")
        return configured
    return "hybrid" if resolve_embedding_provider() == "gemini" else "reranked"


def resolve_similarity_threshold() -> float:
    """Resolve dense similarity threshold calibrated for the active embedding provider."""
    _load_dotenv()
    raw = os.environ.get("SIMILARITY_THRESHOLD", "").strip()
    if raw:
        return float(raw)
    return (
        DEFAULT_GEMINI_SIMILARITY_THRESHOLD
        if resolve_embedding_provider() == "gemini"
        else DEFAULT_SIMILARITY_THRESHOLD
    )


def is_conversational_greeting(text: str) -> bool:
    """Return True only when the entire message is a greeting, courtesy, or capability check."""
    normalized = re.sub(r"[^\w\s]", " ", text.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return False
    if normalized in GREETING_PHRASES:
        return True
    tokens = normalized.split()
    if len(tokens) <= 3 and all(t in GREETING_PHRASES for t in tokens):
        return True
    return False


def _generate_greeting_reply(question: str) -> str:
    """Generate a friendly, language-matched greeting explaining supported Zomato help topics."""
    prompt = (
        "Role: You are a warm, concise Zomato customer support assistant.\n"
        "The customer just greeted or thanked you.\n"
        "Reply naturally in the same language/style they used (English, Hindi, or Hinglish) in 1-2 short sentences, "
        "and invite them to share their order issue (such as refunds, cancellations, delivery delays, payment/COD, "
        "Gold/promos, food quality, or account help).\n\n"
        f"Customer message: {question}\n"
        "Reply:"
    )
    return generate_chat(prompt, max_new_tokens=96)


def _needs_query_normalization(question: str, history: list[dict] | None) -> bool:
    """Decide whether to translate/contextualize the query before dense similarity gating."""
    if history:
        return True
    if any(ord(ch) > 127 for ch in question):
        return True
    tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    return bool(tokens & HINGLISH_HINTS)


def _rewrite_query_for_retrieval(question: str, history: list[dict] | None = None) -> str:
    """Translate or contextualize a user message into a concise English policy search query."""
    history_lines = []
    for turn in (history or [])[-4:]:
        role = "Customer" if turn.get("role") == "user" else "Assistant"
        content = str(turn.get("content", "")).strip()
        if content:
            history_lines.append(f"{role}: {content}")
    history_text = "\n".join(history_lines)

    prompt = (
        "Task: Rewrite the latest customer message into a single short, standalone English search query "
        "for looking up Zomato customer support policies (refunds, cancellations, delivery delays, payments/COD, "
        "account, food quality, promos/Gold, contactless delivery, gift cards, restaurant partner payouts).\n"
        "Rules:\n"
        "- If the message is in Hindi, Hinglish, or another language, translate its exact meaning into English.\n"
        "- If it is a short follow-up reply, resolve pronouns/missing context using the Conversation History.\n"
        "- Preserve out-of-scope topics faithfully; do NOT force unrelated topics into Zomato terms.\n"
        "- Output ONLY the rewritten English query (no quotes, no explanation).\n\n"
    )
    if history_text:
        prompt += f"Conversation History:\n{history_text}\n\n"
    prompt += f"Latest customer message: {question}\nEnglish search query:"

    rewritten = generate_chat(prompt, max_new_tokens=48).strip().strip('"').strip("'")
    return rewritten or question


def load_rag_prompt(path=RAG_PROMPT_PATH):
    """Load the RAG answer prompt template."""
    return Path(path).read_text(encoding="utf-8")


def build_rag_prompt(question, docs, prompt_path=RAG_PROMPT_PATH, history=None):
    """Render optional conversation history, context, and question into the RAG prompt template."""
    template = load_rag_prompt(prompt_path)
    context = "\n".join(f"- {d['text']}" for d in docs)
    history_lines = []
    for turn in (history or [])[-6:]:
        role = "Customer" if turn.get("role") == "user" else "Assistant"
        content = str(turn.get("content", "")).strip()
        if content:
            history_lines.append(f"{role}: {content}")
    history_block = f"Conversation History:\n" + "\n".join(history_lines) + "\n\n" if history_lines else ""
    if "{history_block}" in template:
        return template.format(history_block=history_block, context=context, question=question)
    return template.format(context=context, question=question)


def answer_with_details(
    question,
    threshold=None,
    retriever_name=None,
    top_k=3,
    use_guardrail=True,
    history=None,
):
    """Handle greetings, multilingual/multi-turn retrieval, similarity gating, and grounded response."""
    if is_conversational_greeting(question):
        return {
            "answer": _generate_greeting_reply(question),
            "refused": False,
            "is_greeting": True,
            "top_dense_similarity": None,
            "retrieved_docs": [],
        }

    active_threshold = resolve_similarity_threshold() if threshold is None else float(threshold)
    active_retriever = resolve_best_retriever() if retriever_name is None else retriever_name

    search_query = question
    dense_top = retrieve_dense(question, top_k=1)
    top_sim = dense_top[0]["score"] if dense_top else 0.0

    if _needs_query_normalization(question, history) or (
        use_guardrail and 0.58 <= top_sim < active_threshold
    ):
        rewritten = _rewrite_query_for_retrieval(question, history=history)
        if rewritten and rewritten.lower() != question.strip().lower():
            rewritten_top = retrieve_dense(rewritten, top_k=1)
            rewritten_sim = rewritten_top[0]["score"] if rewritten_top else 0.0
            if rewritten_sim >= top_sim:
                top_sim = rewritten_sim
                search_query = rewritten

    if use_guardrail and top_sim < active_threshold:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "is_greeting": False,
            "top_dense_similarity": float(top_sim),
            "retrieved_docs": [],
        }

    retriever_fn = RETRIEVERS[active_retriever]
    docs = retriever_fn(search_query, top_k=top_k)
    prompt = build_rag_prompt(question, docs, history=history)
    response = generate_chat(prompt, max_new_tokens=220)
    return {
        "answer": response,
        "refused": False,
        "is_greeting": False,
        "top_dense_similarity": float(top_sim),
        "retrieved_docs": docs,
    }


def answer(question, threshold=None, retriever_name=None, top_k=3, history=None):
    """Return the assistant's grounded policy answer or refusal string."""
    return answer_with_details(
        question,
        threshold=threshold,
        retriever_name=retriever_name,
        top_k=top_k,
        use_guardrail=True,
        history=history,
    )["answer"]
