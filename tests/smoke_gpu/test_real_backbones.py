"""Optional GPU check with the real checkpoints: ``pytest -m gpu tests/smoke_gpu``."""
import pytest
import torch

from vnli.lib.config import ConfigLoader
from vnli.lib.experiment import ExperimentRunner

pytestmark = pytest.mark.gpu


class TestRealBackbones:
    @pytest.mark.parametrize("path", ["configs/grip/main.yaml", "configs/sahlm/main.yaml",
                                      "configs/sahlm/fusions/cross_attention.yaml"])
    def test_smoke_run(self, paths, path):
        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available")
        config = ConfigLoader(paths).load(path, "vimednli", 42, smoke=True)
        runner = ExperimentRunner(paths)
        result = runner.train(config)
        assert runner.evaluate(config.run_id)["macro_f1"] == pytest.approx(
            result["test"]["macro_f1"])
