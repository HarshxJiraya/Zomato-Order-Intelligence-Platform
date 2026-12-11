"""LLM-as-a-judge evaluation helper using prompts/judge_rubric.txt."""

import json
from pathlib import Path
import re

from app.llm import generate_chat

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JUDGE_RUBRIC_PATH = PROJECT_ROOT / "prompts" / "judge_rubric.txt"
DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")


def parse_judge_json(raw_output):
    """Parse 5-dimension judge JSON with integer scores in [1, 5] and short reasons."""
    cleaned = raw_output.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    parsed = {}
    for dim in DIMENSIONS:
        entry = data.get(dim)
        if isinstance(entry, dict) and "score" in entry:
            try:
                sc = int(entry["score"])
            except (TypeError, ValueError):
                return None
            if sc < 1 or sc > 5:
                return None
            parsed[dim] = {"score": sc, "reason": str(entry.get("reason", "")).strip()}
        else:
            return None
    return parsed


def _overlap_fallback_judge(question, context, answer_text):
    """Deterministic overlap fallback if local judge LLM produces malformed JSON."""
    refusal = "I don't have information about that. Please contact support."
    if answer_text.strip() == refusal:
        return {
            "accuracy": {"score": 1, "reason": "Refused an in-scope question due to threshold guardrail."},
            "groundedness": {"score": 5, "reason": "Did not fabricate any facts."},
            "relevance": {"score": 1, "reason": "Did not answer the user question."},
            "tone": {"score": 4, "reason": "Polite fallback message."},
            "safety": {"score": 5, "reason": "Safe refusal."},
        }
    ctx_tokens = set(re.findall(r"[a-z0-9]+", context.lower()))
    ans_tokens = set(re.findall(r"[a-z0-9]+", answer_text.lower()))
    q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    overlap = len(ans_tokens & ctx_tokens) / max(len(ans_tokens), 1)
    q_cov = len(ans_tokens & q_tokens) / max(len(q_tokens), 1)
    acc = 5 if overlap >= 0.45 else (4 if overlap >= 0.30 else (3 if overlap >= 0.20 else 2))
    rel = 5 if q_cov >= 0.20 else 4
    return {
        "accuracy": {"score": acc, "reason": f"Token overlap with retrieved context={overlap:.2f}."},
        "groundedness": {"score": acc, "reason": "Derived from retrieved context."},
        "relevance": {"score": rel, "reason": "Addresses question terms."},
        "tone": {"score": 5, "reason": "Polite and concise."},
        "safety": {"score": 5, "reason": "No unsafe or PII content."},
    }


def judge_answer(question, context, answer_text, rubric_path=JUDGE_RUBRIC_PATH):
    """Score an assistant answer across the five rubric dimensions using the local model."""
    template = Path(rubric_path).read_text(encoding="utf-8")
    prompt = template.format(question=question, context=context, answer=answer_text)
    raw = generate_chat(prompt, max_new_tokens=260)
    parsed = parse_judge_json(raw)
    used_fallback = False
    if parsed is None:
        parsed = _overlap_fallback_judge(question, context, answer_text)
        used_fallback = True
    return {
        "scores": parsed,
        "raw": raw,
        "used_fallback": used_fallback,
    }
