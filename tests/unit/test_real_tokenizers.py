"""Input contract with the public tokenizers (downloads tokenizer files only)."""
import pytest
from transformers import AutoTokenizer

from vnli.grip.pooling import RoleMasks
from vnli.lib.data import NLIExample, PairCollator
from vnli.sahlm.collator import PromptCollator
from vnli.sahlm.prompts import PromptFactory

pytestmark = pytest.mark.network
PAIRS = [NLIExample("0", "Hà Nội là thủ đô.", "Thủ đô ở miền Bắc.", 0),
         NLIExample("1", "Mưa. " * 300, "Trời nắng. " * 300, 1)]


class TestEncoderTokenizers:
    @pytest.mark.parametrize("name", ["uitnlp/CafeBERT", "FacebookAI/xlm-roberta-base",
                                      "microsoft/mdeberta-v3-base", "microsoft/infoxlm-base"])
    def test_roles_survive_truncation(self, name):
        tokenizer = AutoTokenizer.from_pretrained(name)
        batch = PairCollator(tokenizer, 128).encode(PAIRS)
        assert batch["input_ids"].shape == (2, 128)
        premise, hypothesis = RoleMasks(tokenizer.sep_token_id)(**batch)
        assert premise.any(1).all() and hypothesis.any(1).all()
        ids = batch["input_ids"][0]
        assert tokenizer.decode(ids[premise[0]]).strip() == PAIRS[0].premise
        assert tokenizer.decode(ids[hypothesis[0]]).strip() == PAIRS[0].hypothesis


class TestDecoderTokenizers:
    @pytest.mark.parametrize("name", ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen3-1.7B-Base"])
    def test_chat_markers_are_single_tokens(self, name):
        tokenizer = AutoTokenizer.from_pretrained(name)
        batch = PromptCollator(tokenizer, PromptFactory.create("qwen", "vinli"), 512).encode(
            PAIRS[:1])
        marker = tokenizer.convert_tokens_to_ids("<|im_start|>")
        assert batch["input_ids"].eq(marker).sum() == 3
        assert PAIRS[0].premise in tokenizer.decode(batch["input_ids"][0])
