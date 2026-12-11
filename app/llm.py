"""Shared local HuggingFace LLM loader and deterministic chat generation helper."""

from functools import lru_cache
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_LLM_MODEL = os.environ.get("ZOMATO_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


@lru_cache(maxsize=2)
def get_llm(model_name=DEFAULT_LLM_MODEL):
    """Load and cache the local tokenizer and causal language model on CPU/GPU."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    model.eval()
    return tokenizer, model


def generate_chat(prompt_text, max_new_tokens=128, model_name=DEFAULT_LLM_MODEL):
    """Run deterministic greedy decoding via apply_chat_template(return_dict=True)."""
    tokenizer, model = get_llm(model_name)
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
