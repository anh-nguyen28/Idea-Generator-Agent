from __future__ import annotations

import time
from typing import Callable, TypeVar

from google import genai
from google.genai import types

from .config import (
    LLM_BACKOFF_BASE_SEC,
    LLM_MAX_RETRIES,
    MODEL,
)

T = TypeVar("T")


def create_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def _backoff_sleep(attempt: int) -> None:
    time.sleep(LLM_BACKOFF_BASE_SEC**attempt)


def with_retries(operation: Callable[[], T], label: str = "llm") -> T:
    last_err: Exception | None = None
    for attempt in range(LLM_MAX_RETRIES):
        try:
            return operation()
        except Exception as e:  # noqa: BLE001 — demo-friendly resilience
            last_err = e
            if attempt < LLM_MAX_RETRIES - 1:
                _backoff_sleep(attempt)
    assert last_err is not None
    raise last_err


def call_agent(
    client: genai.Client,
    system_prompt: str,
    user_message: str,
    *,
    model: str = MODEL,
    max_output_tokens: int = 2048,
) -> tuple[str, int, int]:
    def _do():
        response = client.models.generate_content(
            model=model,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=max_output_tokens,
            ),
        )
        usage = response.usage_metadata
        return response.text, usage.prompt_token_count, usage.candidates_token_count

    return with_retries(_do, "generate_content")


def stream_agent(
    client: genai.Client,
    system_prompt: str,
    user_message: str,
    placeholder,
    *,
    model: str = MODEL,
    max_output_tokens: int = 2048,
) -> tuple[str, int, int]:
    """Stream to Streamlit placeholder; must run on main thread."""
    full_text = ""
    input_tokens = output_tokens = 0

    def _run_stream():
        nonlocal full_text, input_tokens, output_tokens
        full_text = ""
        input_tokens = output_tokens = 0
        for chunk in client.models.generate_content_stream(
            model=model,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=max_output_tokens,
            ),
        ):
            if chunk.text:
                full_text += chunk.text
                placeholder.markdown(full_text + "▌")
            if chunk.usage_metadata:
                input_tokens = chunk.usage_metadata.prompt_token_count or input_tokens
                output_tokens = chunk.usage_metadata.candidates_token_count or output_tokens

    with_retries(_run_stream, "generate_content_stream")
    placeholder.markdown(full_text)
    return full_text, input_tokens, output_tokens
