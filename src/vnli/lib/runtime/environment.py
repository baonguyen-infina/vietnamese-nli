from __future__ import annotations

import os
from pathlib import Path


class EnvironmentFile:
    """Minimal ``.env`` reader. Variables that are already set win."""

    FORWARDED = ("HF_TOKEN", "HF_NAMESPACE", "WANDB_API_KEY", "WANDB_ENTITY",
                 "OPENAI_API_KEY", "OPENAI_BASE_URL")
    ALIASES = {"HUGGING_FACE": "HF_TOKEN"}

    @classmethod
    def load(cls, path: Path) -> None:
        if not path.is_file():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.strip().partition("=")
            if separator and not key.startswith("#") and value.strip():
                name = cls.ALIASES.get(key.strip(), key.strip())
                os.environ.setdefault(name, value.strip().strip("'\""))

    @classmethod
    def secrets(cls) -> dict[str, str]:
        return {key: os.environ[key] for key in cls.FORWARDED if os.environ.get(key)}
