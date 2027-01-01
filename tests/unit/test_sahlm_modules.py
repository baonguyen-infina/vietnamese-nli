import pytest
import torch

from vnli.lib.data import NLIExample
from vnli.lib.evaluation import MetricCalculator
from vnli.lib.profiling import ParameterCounter
from vnli.sahlm.fusion import FusionFactory
from vnli.sahlm.prompting import BaseLLMClient, FewShotEvaluator, FewShotPrompt, LabelParser
from vnli.sahlm.prompts import PromptFactory

NAMES = FusionFactory.REGISTRY.names()
ATTENTION = ["cross_attention", "grouped_query_attention", "flash_attention"]


class TestFusionContract:
    @staticmethod
    def build(name):
        torch.manual_seed(0)
        return FusionFactory.create(32, 48, 0.0, {"type": name}).eval()

    def test_all_seven_mechanisms_exist(self):
        assert len(NAMES) == 7

    @pytest.mark.parametrize("name", NAMES)
    def test_output_depends_on_both_branches(self, name):
        """Regression: three fusions once returned the same output for every encoder input."""
        fusion, encoder, decoder = self.build(name), torch.randn(4, 32), torch.randn(4, 48)
        base = fusion(encoder, decoder)
        assert base.shape == (4, 32)
        assert not torch.allclose(base, fusion(torch.randn(4, 32), decoder))
        assert not torch.allclose(base, fusion(encoder, torch.randn(4, 48)))

    @pytest.mark.parametrize("name", NAMES)
    def test_gradients_reach_both_branches(self, name):
        encoder = torch.randn(4, 32, requires_grad=True)
        decoder = torch.randn(4, 48, requires_grad=True)
        self.build(name)(encoder, decoder).square().sum().backward()
        assert encoder.grad.abs().sum(-1).gt(0).all()
        assert decoder.grad.abs().sum(-1).gt(0).all()

    @pytest.mark.parametrize("name", ["cross_attention", "grouped_query_attention"])
    def test_attention_weights_are_informative(self, name):
        fusion = self.build(name)
        query, key, _ = fusion.project(torch.randn(8, 32), torch.randn(8, 48))
        weights = fusion.weights(query, key)
        assert weights.shape == (8, 8, 1, 2)
        torch.testing.assert_close(weights.sum(-1), torch.ones(8, 8, 1))
        assert weights.std(dim=0).max() > 1e-3

    def test_flash_attention_computes_cross_attention(self):
        cross, flash = self.build("cross_attention"), self.build("flash_attention")
        flash.load_state_dict(cross.state_dict())
        encoder, decoder = torch.randn(4, 32), torch.randn(4, 48)
        torch.testing.assert_close(cross(encoder, decoder), flash(encoder, decoder))

    @pytest.mark.parametrize(("name", "millions"), [
        ("self_attention", 5.32), ("concat", 2.16), ("weighted_sum", 2.16), ("gated", 4.33)])
    def test_unchanged_mechanisms_keep_the_reported_size(self, name, millions):
        with torch.device("meta"):
            fusion = FusionFactory.create(768, 2048, 0.15, {"type": name})
        assert ParameterCounter.count(fusion) / 1e6 == pytest.approx(millions, abs=0.006)


class TestEncoderBranch:
    def test_mdeberta_architecture_pools_only_real_tokens(self):
        from transformers import DebertaV2Config, DebertaV2Model

        from vnli.sahlm.branches import EncoderBranch

        branch = EncoderBranch(DebertaV2Model(DebertaV2Config(
            vocab_size=20, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
            intermediate_size=32, relative_attention=True,
            position_biased_input=False))).eval()
        short = torch.tensor([[1, 5, 6, 2]])
        padded = torch.tensor([[1, 5, 6, 2, 0, 0]])
        torch.testing.assert_close(branch(short, short.ne(0).long()),
                                   branch(padded, padded.ne(0).long()), atol=1e-5, rtol=1e-4)


class TestPrompts:
    @pytest.mark.parametrize("family", ["qwen", "llama", "gemma"])
    def test_premise_precedes_hypothesis(self, family):
        text = PromptFactory.create(family, "vinli").render("PPP", "HHH")
        assert 0 < text.index("PPP") < text.index("HHH") < text.index("Trả lời")


class TestLabelParser:
    @pytest.mark.parametrize(("answer", "label"), [
        ("LABEL=neutral", 2), ("**Label: Contradiction**", 1), ("entailment.", 0),
        ("It is not entailment but neutral", -1), ("không rõ", -1), ("", -1)])
    def test_parse(self, answer, label):
        assert LabelParser().parse(answer) == label


class TestFewShotEvaluator:
    class Client(BaseLLMClient):
        def __init__(self):
            self.calls = 0

        def complete(self, prompt):
            self.calls += 1
            return "LABEL=entailment" if "câu 0" in prompt else "???"

    def test_answers_are_cached_and_invalid_ones_count_as_errors(self, tmp_path):
        client = self.Client()
        rows = [NLIExample(str(i), f"câu {i}", "h", 0) for i in range(2)]
        evaluator = FewShotEvaluator(client, FewShotPrompt(), tmp_path)
        report = evaluator.run(rows)
        assert report["invalid_answers"] == 1 and report["test"]["accuracy"] == 0.5
        with evaluator.answers_path.open("a", encoding="utf-8") as handle:
            handle.write('{"prompt": "cut of')
        assert evaluator.run(rows) == report and client.calls == 2


class TestMetrics:
    def test_macro_f1_covers_absent_classes(self):
        metrics = MetricCalculator.compute([0, 0], [0, 0])
        assert metrics["accuracy"] == 1 and metrics["macro_f1"] == pytest.approx(1 / 3)
        assert MetricCalculator.confusion([1, 2], [2, 2])[1] == [0, 0, 1]
