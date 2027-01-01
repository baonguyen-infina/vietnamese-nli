from __future__ import annotations

import re
from collections.abc import Sequence

from vnli.lib.data import LabelSchema


class FewShotPrompt:
    """Zero-shot when ``demonstrations`` is empty."""

    INSTRUCTION = (
        "Phân loại quan hệ NLI giữa Premise và Hypothesis.\nCác nhãn:\n"
        "- entailment: Premise suy ra Hypothesis đúng.\n"
        "- contradiction: Premise mâu thuẫn với Hypothesis.\n"
        "- neutral: Hypothesis có thể đúng nhưng không được suy ra từ Premise "
        "(chứa thông tin mới).\n\nChọn 1 trong 3: entailment, neutral, contradiction.")

    def __init__(self, demonstrations: Sequence[dict[str, str]] = ()):
        self.demonstrations = tuple(demonstrations)

    def render(self, premise: str, hypothesis: str) -> str:
        parts = [self.INSTRUCTION, "\n\n"]
        for index, item in enumerate(self.demonstrations, start=1):
            parts.append(f"Ví dụ {index}:\nPremise: {item['premise']}\n"
                         f"Hypothesis: {item['hypothesis']}\nLABEL={item['label']}\n\n")
        if self.demonstrations:
            parts.append("\nBÂY GIỜ:\n\n")
        parts.append(f"Premise: {premise}\nHypothesis: {hypothesis}\nLABEL=")
        return "".join(parts)


class LabelParser:
    """Reads an explicit ``LABEL=``, otherwise requires exactly one label in the answer."""

    INVALID = -1
    NAMES = "|".join(LabelSchema.NAMES)
    EXPLICIT = re.compile(rf"label\W*[:=]\W*({NAMES})\b")
    ANY = re.compile(rf"\b({NAMES})\b")

    def parse(self, answer: str) -> int:
        text = answer.lower()
        explicit = self.EXPLICIT.findall(text)
        if explicit:
            return LabelSchema.encode(explicit[-1])
        mentioned = set(self.ANY.findall(text))
        return LabelSchema.encode(mentioned.pop()) if len(mentioned) == 1 else self.INVALID
