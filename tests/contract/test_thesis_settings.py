"""Training settings stated in Chapter 5 of the thesis (table "Thiết lập tinh chỉnh")."""
import pytest

from vnli.lib.config import ConfigLoader
from vnli.sahlm.branches import LoraSettings

SHARED = {"precision": "bf16", "eval_precision": "fp32", "max_grad_norm": 1.0}
GRIP = {**SHARED, "learning_rate": 1e-5, "warmup_ratio": 0.06, "weight_decay": 0.005,
        "batch_size": 4, "gradient_accumulation": 4, "epochs": 7, "eval_every_steps": 100,
        "patience": 5, "ema_decay": 0.992, "ema_start_step": 100}
SAHLM = {**SHARED, "learning_rate": 2e-5, "warmup_ratio": 0.05, "weight_decay": 0.01,
         "gradient_accumulation": 1, "epochs": 10, "eval_every_steps": None, "patience": 3,
         "ema_decay": None}


class TestThesisSettings:
    LENGTHS = {"vinli": 512, "vianli": 512, "vimednli": 256}

    @pytest.mark.parametrize("dataset", LENGTHS)
    @pytest.mark.parametrize(("method", "expected"), [("grip", GRIP), ("sahlm", SAHLM)])
    def test_main_configuration(self, paths, method, expected, dataset):
        config = ConfigLoader(paths).load(f"configs/{method}/main.yaml", dataset, 42)
        assert {key: getattr(config.training, key) for key in expected} == expected
        assert config.max_length == self.LENGTHS[dataset]
        if method == "sahlm":
            batch = 32 if dataset == "vimednli" else 16
            assert (config.training.batch_size, config.training.eval_batch_size) == (batch, batch)

    def test_grip_regularization(self, paths):
        model = ConfigLoader(paths).load("configs/grip/main.yaml", "vinli", 42).model
        assert model["label_smoothing"] == 0.02
        assert model["msd_rates"] == [0.1, 0.2, 0.3, 0.4, 0.5]

    def test_sahlm_lora(self, paths):
        model = ConfigLoader(paths).load("configs/sahlm/main.yaml", "vinli", 42).model
        lora = LoraSettings.from_mapping(model["lora"])
        assert (lora.rank, lora.alpha, model["quantize"]) == (32, 64, True)
