from __future__ import annotations

import os
from abc import ABC, abstractmethod


class BaseLLMClient(ABC):
    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Return the model's answer to one user message."""


class OpenAICompatibleClient(BaseLLMClient):
    """Works with OpenAI and with vLLM or hosted servers through ``OPENAI_BASE_URL``."""

    def __init__(self, model: str, max_tokens: int, temperature: float | None):
        from openai import OpenAI

        self.client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None, max_retries=5)
        self.options = {"model": model, "max_completion_tokens": max_tokens}
        if temperature is not None:
            self.options["temperature"] = temperature

    def complete(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}], **self.options)
        return response.choices[0].message.content or ""
