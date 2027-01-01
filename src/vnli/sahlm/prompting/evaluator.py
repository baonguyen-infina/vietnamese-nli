from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vnli.lib.config.schema import StrictConfig
from vnli.lib.data import NLIExample
from vnli.lib.evaluation import MetricCalculator
from vnli.lib.io import AtomicWriter
from vnli.sahlm.prompting.client import BaseLLMClient
from vnli.sahlm.prompting.prompt import FewShotPrompt, LabelParser


@dataclass(frozen=True)
class PromptingConfig(StrictConfig):
    name: str
    label: str
    model: str
    shots: int = 0
    max_tokens: int = 1024
    temperature: float | None = 0.0  # null for models that reject the parameter


class FewShotEvaluator:
    """Appends every answer to disk, so an interrupted run never pays twice."""

    def __init__(self, client: BaseLLMClient, prompt: FewShotPrompt, output_dir: Path):
        self.client, self.prompt = client, prompt
        self.output_dir = Path(output_dir)
        self.answers_path = self.output_dir / "answers.jsonl"
        self.parser = LabelParser()

    def run(self, examples: Sequence[NLIExample]) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        answers = self._load()
        predicted = []
        with self.answers_path.open("a", encoding="utf-8") as handle:
            for item in examples:
                text = self.prompt.render(" ".join(item.premise.split()),
                                          " ".join(item.hypothesis.split()))
                key = hashlib.sha256(text.encode()).hexdigest()
                if key not in answers:
                    answers[key] = self.client.complete(text)
                    handle.write(json.dumps({"id": item.id, "prompt": key,
                                             "answer": answers[key]}, ensure_ascii=False) + "\n")
                    handle.flush()
                predicted.append(self.parser.parse(answers[key]))
        gold = [item.label for item in examples]
        report = {"examples": len(gold), "test": MetricCalculator.compute(gold, predicted),
                  "invalid_answers": predicted.count(LabelParser.INVALID)}
        AtomicWriter.json(self.output_dir / "report.json", report)
        return report

    def _load(self) -> dict[str, str]:
        if not self.answers_path.exists():
            return {}
        answers = {}
        for line in self.answers_path.read_text(encoding="utf-8").split("\n"):
            try:
                row = json.loads(line)
                answers[row["prompt"]] = row["answer"]
            except ValueError:
                continue  # blank line or a write cut off by an interruption
        return answers
