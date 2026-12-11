"""Output guardrails: PII redaction and allow-listed domain link filtering."""

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "help.zomato.com",
    "support.zomato.com",
}

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_PATTERN = re.compile(r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)")
PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+91[\s-]?)?(?:\d{5}[\s-]?\d{5}|\d{3}[\s-]?\d{3}[\s-]?\d{4}|\d{10})(?!\d)"
)
URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", flags=re.IGNORECASE)


def mask_pii(text):
    """Mask email addresses, 16-digit card-like numbers, and 10-digit mobile numbers."""
    masked = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", text)
    masked = CARD_PATTERN.sub("[CARD_REDACTED]", masked)
    masked = PHONE_PATTERN.sub("[PHONE_REDACTED]", masked)
    return masked


def filter_links(text, allowed_domains=ALLOWED_DOMAINS):
    """Remove any URL whose domain is not in allowed_domains."""

    def _replace_url(match):
        raw_url = match.group(0)
        stripped = raw_url.rstrip(".,;:!?)")
        trailing = raw_url[len(stripped):]
        candidate = stripped if stripped.lower().startswith(("http://", "https://")) else f"https://{stripped}"
        host = (urlparse(candidate).hostname or "").lower()
        if host in allowed_domains:
            return raw_url
        return f"[LINK_REMOVED]{trailing}"

    return URL_PATTERN.sub(_replace_url, text)


def sanitize_output(text, allowed_domains=ALLOWED_DOMAINS):
    """Apply PII masking and non-allow-listed link removal to assistant output."""
    return filter_links(mask_pii(text), allowed_domains=allowed_domains)
