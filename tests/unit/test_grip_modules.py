import pytest
import torch

from vnli.grip.fusion import GatedResidualFusion
from vnli.grip.heads import LinearHead, MultiSampleDropoutHead
from vnli.grip.pooling import AttentiveScorer, RoleMasks
from vnli.grip.readouts import ReadoutFactory
from vnli.lib.config import ConfigLoader
from vnli.lib.profiling import ParameterCounter


class TestRoleMasks:
    def test_special_and_padding_tokens_are_excluded(self):
        ids = torch.tensor([[0, 5, 6, 2, 2, 7, 8, 9, 2, 1]])
        premise, hypothesis = RoleMasks(2)(ids, ids.ne(1))
        assert premise.nonzero()[:, 1].tolist() == [1, 2]
        assert hypothesis.nonzero()[:, 1].tolist() == [5, 6, 7]


class TestPooling:
    def test_tokens_outside_the_mask_have_no_influence(self):
        scorer, states = AttentiveScorer(8), torch.randn(1, 6, 8)
        mask = torch.tensor([[False, True, True, False, False, False]])
        changed = states.clone()
        changed[:, 3:] += 100
        torch.testing.assert_close(scorer(states, mask), scorer(changed, mask))

    def test_an_empty_role_gives_zeros(self):
        pooled = AttentiveScorer(8)(torch.randn(1, 4, 8), torch.zeros(1, 4, dtype=torch.bool))
        assert pooled.eq(0).all()


class TestGate:
    def test_initial_bias_and_cls_coefficient(self):
        fusion = GatedResidualFusion(8)
        assert fusion.gate.bias.eq(-1).all()
        cls, relation = torch.randn(2, 8), torch.randn(2, 8)
        torch.testing.assert_close(fusion.combine(cls, relation, torch.zeros(2, 8)), cls)


class TestReadoutParameterCounts:
    """Totals reported in the thesis for d = 1024, including the classifier."""

    CASES = {
        "main": 2_761_859,
        "readouts/cls_mlp": 2_762_052,
        "readouts/tap_cls": 2_762_969,
        "readouts/direct_projection": 6_300_675,
    }

    @staticmethod
    def count(paths, name):
        config = ConfigLoader(paths).load(f"configs/grip/{name}.yaml", "vinli", 42)
        with torch.device("meta"):
            readout = ReadoutFactory.create(1024, 0.1, config.model["readout"])
            head = LinearHead(1024, 0.0, 0.1)
        return ParameterCounter.count(readout) + ParameterCounter.count(head)

    @pytest.mark.parametrize(("name", "expected"), CASES.items())
    def test_reported_counts(self, paths, name, expected):
        assert self.count(paths, name) == expected

    @pytest.mark.parametrize("name", ["ablations/no_gate", "ablations/concat_only"])
    def test_matched_ablations_stay_within_one_percent(self, paths, name):
        assert abs(self.count(paths, name) / self.CASES["main"] - 1) < 0.01


class TestReadoutInputs:
    @pytest.mark.parametrize("options", [
        {"type": "grip"}, {"type": "grip", "pooling": "shared"},
        {"type": "grip", "pooling": "mean"}, {"type": "grip", "gated": False},
        {"type": "grip", "bottleneck": None},
        {"type": "grip", "features": ["premise", "hypothesis"]}, {"type": "tap_cls"}])
    def test_token_level_readouts_use_both_sentences(self, options):
        readout = ReadoutFactory.create(16, 0.0, options).eval()
        states = torch.randn(1, 6, 16, requires_grad=True)
        premise = torch.tensor([[False, True, True, False, False, False]])
        hypothesis = torch.tensor([[False, False, False, False, True, True]])
        readout(states, premise, hypothesis).square().sum().backward()
        used = states.grad.abs().sum(-1)[0] > 0
        assert used.tolist() == [True, True, True, False, True, True]

    def test_cls_mlp_ignores_content_tokens(self):
        readout = ReadoutFactory.create(16, 0.0, {"type": "cls_mlp", "hidden": 20})
        states = torch.randn(1, 4, 16, requires_grad=True)
        readout(states, None, None).sum().backward()
        assert states.grad[:, 1:].eq(0).all()


class TestMultiSampleDropout:
    def test_loss_is_the_mean_over_masks_and_eval_is_deterministic(self):
        head = MultiSampleDropoutHead(16, 0.0, [0.1, 0.5])
        features, labels = torch.randn(4, 16), torch.tensor([0, 1, 2, 0])
        torch.manual_seed(3)
        loss = head(features, labels).loss
        torch.manual_seed(3)
        losses = [torch.nn.functional.cross_entropy(head.classifier(drop(features)), labels)
                  for drop in head.dropouts]
        torch.testing.assert_close(loss, torch.stack(losses).mean())
        head.eval()
        assert torch.equal(head(features).logits, head.classifier(features))
