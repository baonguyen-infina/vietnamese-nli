"""Decoder inputs in the chat format of each model family."""
from __future__ import annotations

from abc import ABC, abstractmethod

from vnli.lib.modeling import Registry


class BasePrompt(ABC):
    """Every template contains the full control-token sequence, including BOS if any."""

    SYSTEM = "Bạn là một mô hình ngôn ngữ phân loại NLI tiếng Việt."
    LABELS = "{entailment, neutral, contradiction}"
    TASKS = {
        "vianli": "Phân tích cặp câu adversarial tiếng Việt.",
        "vimednli": "Phân tích cặp câu y tế tiếng Việt.",
        "vinli": "Phân tích cặp câu tiếng Việt thông thường.",
        "toy": "Phân tích cặp câu tiếng Việt thông thường.",
    }

    def __init__(self, dataset: str):
        if dataset not in self.TASKS:
            raise ValueError(f"No prompt for dataset {dataset!r}")
        self.task = self.TASKS[dataset]

    def user_message(self, premise: str, hypothesis: str) -> str:
        return (f"### Câu hỏi: {self.task}\nPremise: {premise}\nHypothesis: {hypothesis}\n"
                f"### Trả lời chỉ một nhãn trong {self.LABELS}.")

    @abstractmethod
    def render(self, premise: str, hypothesis: str) -> str: ...


class QwenPrompt(BasePrompt):
    def render(self, premise, hypothesis):
        return (f"<|im_start|>system\n{self.SYSTEM}<|im_end|>\n<|im_start|>user\n"
                f"{self.user_message(premise, hypothesis)}<|im_end|>\n<|im_start|>assistant\n")


class LlamaPrompt(BasePrompt):
    def render(self, premise, hypothesis):
        return (f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
                f"{self.SYSTEM}<|eot_id|><|start_header_id|>user<|end_header_id|>\n"
                f"{self.user_message(premise, hypothesis)}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n")


class GemmaPrompt(BasePrompt):
    def render(self, premise, hypothesis):
        return (f"<bos><start_of_turn>user\n### Hệ thống:\n{self.SYSTEM}\n\n"
                f"### Câu hỏi: {self.task}\nPremise / Sentence 1: {premise}\n"
                f"Hypothesis / Sentence 2: {hypothesis}\n"
                f"### Trả lời chỉ một nhãn trong {self.LABELS}.\n<end_of_turn>\n"
                "<start_of_turn>model\n")


class PromptFactory:
    REGISTRY: Registry[type[BasePrompt]] = Registry("prompt", {
        "qwen": QwenPrompt, "llama": LlamaPrompt, "gemma": GemmaPrompt})

    @classmethod
    def create(cls, family: str, dataset: str) -> BasePrompt:
        return cls.REGISTRY.get(family)(dataset)
