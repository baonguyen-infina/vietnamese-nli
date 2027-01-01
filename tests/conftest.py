"""Shared fixtures: tiny checkpoints saved locally, so the suite runs offline on a CPU."""
from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    LlamaConfig,
    LlamaModel,
    PreTrainedTokenizerFast,
    XLMRobertaConfig,
    XLMRobertaModel,
)

import vnli.grip
import vnli.sahlm  # noqa: F401
from vnli.lib.config import ConfigLoader
from vnli.lib.experiment import ExperimentRunner
from vnli.lib.paths import ProjectPaths

ROOT = Path(__file__).resolve().parents[1]


class TinyCheckpoints:
    """Builds loadable encoder and decoder folders with a word-level tokenizer."""

    WORDS = "mai nuôi mèo không thích đọc sách đen premise hypothesis".split()
    SPECIAL = ["<s>", "<pad>", "</s>", "<unk>"]

    def __init__(self, folder: Path):
        self.folder = folder
        self.vocabulary = {word: i for i, word in enumerate(self.SPECIAL + self.WORDS)}

    def tokenizer(self, folder: Path) -> None:
        backend = Tokenizer(models.WordLevel(self.vocabulary, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(
            single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
            special_tokens=[("<s>", 0), ("</s>", 2)])
        PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<s>", eos_token="</s>",
                                sep_token="</s>", cls_token="<s>", pad_token="<pad>",
                                unk_token="<unk>").save_pretrained(folder)

    def encoder(self) -> Path:
        folder = self.folder / "encoder"
        torch.manual_seed(0)
        XLMRobertaModel(XLMRobertaConfig(
            vocab_size=len(self.vocabulary), hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, intermediate_size=64, max_position_embeddings=130,
            type_vocab_size=1, bos_token_id=0, pad_token_id=1,
            eos_token_id=2)).save_pretrained(folder)
        self.tokenizer(folder)
        return folder

    def decoder(self) -> Path:
        folder = self.folder / "decoder"
        torch.manual_seed(1)
        LlamaModel(LlamaConfig(
            vocab_size=len(self.vocabulary), hidden_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
            bos_token_id=0, eos_token_id=2, pad_token_id=1)).save_pretrained(folder)
        self.tokenizer(folder)
        return folder


@pytest.fixture(scope="session", autouse=True)
def small_thread_pool():
    torch.set_num_threads(2)


@pytest.fixture(scope="session")
def encoder_path(tmp_path_factory) -> Path:
    return TinyCheckpoints(tmp_path_factory.mktemp("encoder")).encoder()


@pytest.fixture(scope="session")
def decoder_path(tmp_path_factory) -> Path:
    return TinyCheckpoints(tmp_path_factory.mktemp("decoder")).decoder()


@pytest.fixture
def paths(tmp_path, monkeypatch) -> ProjectPaths:
    monkeypatch.setenv("VNLI_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("VNLI_DATA_DIR", str(tmp_path / "data"))
    return ProjectPaths(ROOT)


class ExperimentFactory:
    """Loads a real config and replaces only the backbones and run length."""

    COMMON = ("tracking.backend=none", "tracking.every_steps=1", "storage.backend=none",
              "training.num_workers=0", "training.batch_size=8", "training.gradient_accumulation=2",
              "training.epochs=2", "training.learning_rate=0.001")

    def __init__(self, paths, encoder, decoder):
        self.loader = ConfigLoader(paths)
        self.runner = ExperimentRunner(paths, torch.device("cpu"))
        self.encoder, self.decoder = encoder, decoder

    def config(self, path: str, *overrides: str, seed: int = 42):
        raw = self.loader.load(path, "toy", seed)
        tiny = [f"model.encoder={self.encoder}"] if raw.model.get("encoder") else []
        if raw.method == "grip":
            tiny += ["model.revision=null", "training.eval_every_steps=2",
                     "training.ema_start_step=1", "training.patience=0"]
        elif raw.model.get("decoder"):
            tiny += [f"model.decoder={self.decoder}", "model.quantize=false"]
        return self.loader.load(path, "toy", seed, overrides=[*self.COMMON, *tiny, *overrides])


@pytest.fixture
def experiments(paths, encoder_path, decoder_path) -> ExperimentFactory:
    return ExperimentFactory(paths, encoder_path, decoder_path)
