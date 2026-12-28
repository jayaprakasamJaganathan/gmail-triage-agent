"""OpenAI SDK adapter configured for an OpenAI-compatible local Ollama server."""

from __future__ import annotations

import json
import re
import time
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from observability import get_logger

logger = get_logger("llm")
T = TypeVar("T", bound=BaseModel)


def _strip_code_fences(raw_text: str) -> str:
    """Remove optional Markdown JSON code fences emitted by local LLMs."""
    cleaned = raw_text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return cleaned


class OllamaOpenAIClient:
    """Wrapper around `openai.OpenAI` pointed at Ollama's `/v1` endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: int = 2,
        backoff_seconds: float = 1.5,
    ) -> str:
        """Generate a plain-text completion with exponential-backoff retries."""
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 2):
            start = time.perf_counter()
            logger.info(
                "LLM call started | model=%s | attempt=%d/%d | prompt_chars=%d",
                self.model,
                attempt,
                max_retries + 1,
                len(user_prompt),
            )
            try:
                completion = self._client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                elapsed = time.perf_counter() - start
                content = (completion.choices[0].message.content or "").strip()
                usage = completion.usage
                tokens = getattr(usage, "total_tokens", None)
                logger.info(
                    "LLM call completed | model=%s | attempt=%d | elapsed=%.2fs | tokens=%s | output_chars=%d",
                    self.model,
                    attempt,
                    elapsed,
                    tokens if tokens is not None else "n/a",
                    len(content),
                )
                return content
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                elapsed = time.perf_counter() - start
                logger.warning(
                    "LLM call failed | model=%s | attempt=%d/%d | elapsed=%.2fs | error=%s",
                    self.model,
                    attempt,
                    max_retries + 1,
                    elapsed,
                    exc,
                )
                if attempt <= max_retries:
                    sleep_for = backoff_seconds * (2 ** (attempt - 1))
                    time.sleep(sleep_for)
        assert last_exc is not None
        raise last_exc

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        max_repair_attempts: int = 2,
    ) -> T:
        """Request schema-validated JSON with an automatic self-repair retry loop."""
        schema_hint = json.dumps(response_model.model_json_schema(), indent=2)
        enriched_system = (
            f"{system_prompt}\n\n"
            "Respond strictly with valid JSON matching this schema:\n"
            f"{schema_hint}"
        )
        current_prompt = user_prompt
        last_error: ValidationError | None = None

        for attempt in range(1, max_repair_attempts + 2):
            raw_content = self.chat_text(enriched_system, current_prompt)
            cleaned = _strip_code_fences(raw_content)
            try:
                return response_model.model_validate_json(cleaned)
            except ValidationError as exc:
                last_error = exc
                logger.warning(
                    "JSON validation failed | model=%s | attempt=%d/%d | error=%s",
                    self.model,
                    attempt,
                    max_repair_attempts + 1,
                    exc.errors()[:2],
                )
                current_prompt = (
                    f"{user_prompt}\n\n"
                    f"Your previous JSON failed validation with:\n{exc}\n\n"
                    f"Previous output:\n{cleaned}\n\n"
                    "Return ONLY the corrected valid JSON object."
                )
        assert last_error is not None
        raise last_error
