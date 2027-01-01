from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from vnli.lib.data import BaseCollator, NLIExample, PairCollator
from vnli.sahlm.prompts import BasePrompt


class PromptCollator(BaseCollator):
    """Tokenizes one rendered prompt per example."""

    def __init__(self, tokenizer: Any, prompt: BasePrompt, max_length: int,
                 padding: str = "longest"):
        tokenizer.padding_side = "right"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer, self.prompt = tokenizer, prompt
        self.max_length, self.padding = max_length, padding

    def encode(self, examples: Sequence[NLIExample]) -> dict[str, torch.Tensor]:
        texts = [self.prompt.render(self.clean(item.premise), self.clean(item.hypothesis))
                 for item in examples]
        # The template already contains BOS, so the tokenizer must not add a second one.
        encoded = self.tokenizer(texts, add_special_tokens=False, truncation=True,
                                 max_length=self.max_length, padding=self.padding,
                                 return_tensors="pt")
        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}


class SahlmCollator(BaseCollator):
    """Prefixes the inputs of each active branch with its name."""

    def __init__(self, encoder: PairCollator | None = None,
                 decoder: PromptCollator | None = None):
        self.branches = {name: collator for name, collator in
                         (("encoder", encoder), ("decoder", decoder)) if collator}

    def encode(self, examples: Sequence[NLIExample]) -> dict[str, torch.Tensor]:
        return {f"{name}_{key}": value for name, collator in self.branches.items()
                for key, value in collator.encode(examples).items()}
