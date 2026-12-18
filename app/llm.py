"""Shared LLM generation helper supporting Groq Cloud API and local HuggingFace fallback."""

from functools import lru_cache
import os
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LLM_MODEL = os.environ.get("ZOMATO_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def _load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from a local .env file without overriding existing OS env vars."""
    target = env_path or (PROJECT_ROOT / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


_load_dotenv()


def resolve_llm_provider() -> str:
    """Resolve active LLM provider ('groq' or 'local') from environment configuration."""
    _load_dotenv()
    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower()
    if provider == "auto":
        return "groq" if os.environ.get("GROQ_API_KEY", "").strip() else "local"
    if provider in ("groq", "local"):
        return provider
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}. Expected 'auto', 'groq', or 'local'.")


@lru_cache(maxsize=1)
def _get_groq_client() -> httpx.Client:
    """Reuse a persistent HTTPX client for Groq chat completion requests."""
    timeout = float(os.environ.get("GROQ_TIMEOUT_SECONDS", "30"))
    return httpx.Client(timeout=timeout)


@lru_cache(maxsize=2)
def get_llm(model_name=DEFAULT_LLM_MODEL):
    """Load and cache the local tokenizer and causal language model on CPU/GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    model.eval()
    return tokenizer, model


def _generate_groq_chat(prompt_text: str, max_new_tokens: int = 128, model_name: str | None = None) -> str:
    """Generate a deterministic completion via Groq's OpenAI-compatible Chat Completions API."""
    _load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is required when LLM_PROVIDER is 'groq'.")

    resolved_model = (model_name or os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)).strip()
    base_url = os.environ.get("GROQ_API_BASE_URL", DEFAULT_GROQ_BASE_URL).strip().rstrip("/")
    payload = {
        "model": resolved_model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": int(max_new_tokens),
        "temperature": 0.0,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = _get_groq_client().post(f"{base_url}/chat/completions", json=payload, headers=headers)
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Groq API returned no choices: {data}")
    content = choices[0].get("message", {}).get("content") or ""
    return content.strip()


def _generate_local_chat(prompt_text: str, max_new_tokens: int = 128, model_name: str | None = None) -> str:
    """Run deterministic greedy decoding via local HuggingFace apply_chat_template."""
    import torch

    tokenizer, model = get_llm(model_name or DEFAULT_LLM_MODEL)
    messages = [{"role": "user", "content": prompt_text}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
    prompt_len = inputs["input_ids"].shape[1]
    generated = output_ids[0][prompt_len:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def generate_chat(prompt_text, max_new_tokens=128, model_name=None):
    """Generate a deterministic chat completion using Groq Cloud API or local HuggingFace model."""
    provider = resolve_llm_provider()
    if provider == "groq":
        return _generate_groq_chat(prompt_text, max_new_tokens=max_new_tokens, model_name=model_name)
    return _generate_local_chat(prompt_text, max_new_tokens=max_new_tokens, model_name=model_name)
