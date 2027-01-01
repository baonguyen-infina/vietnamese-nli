"""Unchanged components must compute the same numbers as the original paper code.

Set VNLI_GRIP_REPO and VNLI_SAHLM_REPO to checkouts of the two repositories.
"""
import os
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModel

from vnli.grip.heads import LinearHead, MultiSampleDropoutHead
from vnli.grip.model import GripModel
from vnli.grip.readouts import ReadoutFactory
from vnli.sahlm.fusion import FusionFactory
from vnli.sahlm.model import ClassifierHead
from vnli.sahlm.prompts import PromptFactory

pytestmark = pytest.mark.parity


def repository(variable, monkeypatch):
    location = os.environ.get(variable)
    if not location:
        pytest.skip(f"{variable} is not set")
    monkeypatch.syspath_prepend(str(Path(location)))
    for name in [name for name in sys.modules if name == "src" or name.startswith("src.")]:
        monkeypatch.delitem(sys.modules, name)


class TestGripParity:
    RENAMED = {"backbone.": "encoder.", "premise_attention.": "readout.pooler.premise.score.",
               "hypothesis_attention.": "readout.pooler.hypothesis.score.",
               "relation_projection.": "readout.projection.",
               "fusion_gate.": "readout.fusion.gate.", "fusion_norm.": "readout.fusion.norm.",
               "classifier.": "head.classifier."}

    @pytest.mark.parametrize("msd", [False, True])
    @pytest.mark.parametrize(("pooling", "gated"), [("attentive", True), ("mean", True),
                                                     ("attentive", False)])
    def test_logits_and_loss(self, monkeypatch, encoder_path, msd, pooling, gated):
        repository("VNLI_GRIP_REPO", monkeypatch)
        from gated_dual_ema_msd.models.flat_cafebert import FlatCafeBERT

        old = FlatCafeBERT(str(encoder_path), pool_mode="gated_dual", relation_hidden=16,
                           gate_bias=-1.0, label_smoothing=0.02, use_multi_sample_dropout=msd,
                           segment_pooling=pooling, use_gate=gated)
        head = (MultiSampleDropoutHead(32, 0.02, [0.1, 0.2, 0.3, 0.4, 0.5]) if msd
                else LinearHead(32, 0.02, 0.1))
        new = GripModel(AutoModel.from_pretrained(encoder_path),
                        ReadoutFactory.create(32, 0.1, {"type": "grip", "bottleneck": 16,
                                                        "pooling": pooling, "gated": gated}),
                        head, 2)
        state = {}
        for name, tensor in old.state_dict().items():
            prefix = next(p for p in self.RENAMED if name.startswith(p))
            state[self.RENAMED[prefix] + name.removeprefix(prefix)] = tensor
        missing, unexpected = new.load_state_dict(state, strict=False)
        assert not missing and all("fusion.gate" in name or "pooler" in name
                                   for name in unexpected)
        batch = {"input_ids": torch.tensor([[0, 4, 5, 6, 2, 2, 4, 7, 2, 1],
                                             [0, 8, 2, 2, 5, 6, 9, 10, 4, 2]])}
        batch["attention_mask"] = batch["input_ids"].ne(1).long()
        batch["labels"] = torch.tensor([0, 2])
        old.eval(), new.eval()
        expected, actual = old(**batch), new(batch)
        torch.testing.assert_close(actual.logits, expected["logits"])
        torch.testing.assert_close(actual.loss, expected["loss"])
        if msd:  # identical dropout masks when the encoder is deterministic
            old.train(), new.train()
            old.backbone.eval(), new.encoder.eval()
            for model in (old.relation_projection, new.readout):
                model.eval()
            torch.manual_seed(5)
            expected = old(**batch)["loss"]
            torch.manual_seed(5)
            torch.testing.assert_close(new(batch).loss, expected)


class TestSahlmParity:
    CASES = {
        "concat": ("ConcatFusion", (32, 48, 32), {"output": "projection"}),
        "gated": ("GatedFusion", (32, 48, 32), {"encoder_map": "linear_u",
                                                "decoder_map": "linear_v", "gate": "linear_z"}),
        "weighted_sum": ("WeightedSumFusion", (32, 32), {"alpha": "alpha", "output": "proj"}),
        "self_attention": ("SelfAttentionFusion", (32, 32, 8), {
            "input_norm": "norm_in", "layer": "transformer_layer", "output": "output_proj"}),
    }

    @pytest.mark.parametrize("name", CASES)
    def test_unchanged_fusions(self, monkeypatch, name):
        repository("VNLI_SAHLM_REPO", monkeypatch)
        from src import fusion as original

        class_name, arguments, renamed = self.CASES[name]
        old = getattr(original, class_name)(*arguments).eval()
        options = {"feedforward": 128} if name == "self_attention" else {}
        new = FusionFactory.create(32, 48, 0.1, {"type": name, **options}).eval()
        state = new.state_dict()
        source = old.state_dict()
        for key in state:
            part, _, rest = key.partition(".")
            if part in renamed:
                state[key] = source[".".join(filter(None, [renamed[part], rest]))]
        new.load_state_dict(state)
        encoder, decoder = torch.randn(4, 32), torch.randn(4, 48)
        projected = new.project_decoder(decoder) if hasattr(new, "project_decoder") else decoder
        torch.testing.assert_close(new(encoder, decoder), old(encoder, projected))

    def test_classifier_shape(self):
        sizes = [tuple(layer.weight.shape) for layer in ClassifierHead(768, 0.1)
                 if hasattr(layer, "weight")]
        assert sizes == [(768, 768), (256, 768), (64, 256), (3, 64)]

    @pytest.mark.parametrize("dataset", ["vinli", "vianli", "vimednli"])
    @pytest.mark.parametrize("family", ["qwen", "llama", "gemma"])
    def test_prompts(self, monkeypatch, family, dataset):
        repository("VNLI_SAHLM_REPO", monkeypatch)
        from src import prompts

        old = getattr(getattr(prompts, f"{family}_prompt"), f"{dataset}_prompt")("một", "hai")
        new = PromptFactory.create(family, dataset).render("một", "hai")
        assert new.removeprefix("<bos>") == old  # the Gemma tokenizer used to add <bos>
