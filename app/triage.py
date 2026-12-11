"""Prompt-engineered support ticket triage classifier."""

import json
from pathlib import Path
import re

from app.llm import generate_chat

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_LABELS = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)


def load_triage_prompt(path):
    """Load a triage prompt template from disk."""
    return Path(path).read_text(encoding="utf-8")


def format_triage_prompt(prompt_template, text):
    """Inject ticket text into a triage prompt template."""
    if "{ticket_text}" in prompt_template:
        return prompt_template.replace("{ticket_text}", text)
    return f"{prompt_template.rstrip()}\n\nTicket: {text}\nJSON:"


def parse_triage_output(raw_output):
    """Parse JSON with single key 'category' and validate against the six allowed labels."""
    cleaned = raw_output.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"category"}:
        return None
    label = parsed.get("category")
    if not isinstance(label, str) or label not in ALLOWED_LABELS:
        return None
    return label


def classify_ticket_with_raw(text, prompt):
    """Classify a ticket and return (validated_label_or_none, raw_model_output)."""
    full_prompt = format_triage_prompt(prompt, text)
    raw = generate_chat(full_prompt, max_new_tokens=32)
    label = parse_triage_output(raw)
    return label, raw


def classify_ticket(text, prompt):
    """Classify a support ticket deterministically; return validated label or None if invalid."""
    label, _ = classify_ticket_with_raw(text, prompt)
    return label
