import pytest

from vnli.lib.config import ConfigLoader, ExperimentConfig
from vnli.lib.experiment import ExperimentMatrix


class TestConfigLoader:
    def test_changing_the_component_type_drops_the_old_options(self, paths):
        config = ConfigLoader(paths).load("configs/grip/readouts/cls_mlp.yaml", "vinli", 42)
        assert config.model["readout"] == {"type": "cls_mlp", "hidden": 1345}

    def test_same_type_keeps_inherited_options(self, paths):
        config = ConfigLoader(paths).load("configs/grip/ablations/no_gate.yaml", "vinli", 42)
        assert config.model["readout"] == {"type": "grip", "bottleneck": 538,
                                           "gate_bias": -1.0, "gated": False}

    def test_dataset_override(self, paths):
        loader = ConfigLoader(paths)
        sizes = {name: loader.load("configs/sahlm/main.yaml", name, 42).training.batch_size
                 for name in ("vinli", "vimednli")}
        assert sizes == {"vinli": 16, "vimednli": 32}

    def test_typos_are_rejected(self, paths):
        with pytest.raises(ValueError, match="learning_rat"):
            ConfigLoader(paths).load("configs/grip/main.yaml", "vinli", 42,
                                     overrides=["training.learning_rat=1"])

    def test_scientific_notation_override_is_numeric(self, paths):
        config = ConfigLoader(paths).load("configs/grip/main.yaml", "vinli", 42,
                                          overrides=["training.learning_rate=1e-4"])
        assert config.training.learning_rate == 1e-4

    def test_round_trip_and_fingerprint(self, paths):
        loader = ConfigLoader(paths)
        config = loader.load("configs/grip/main.yaml", "vinli", 42)
        assert ExperimentConfig.from_dict(config.to_dict()) == config
        offline = loader.load("configs/grip/main.yaml", "vinli", 42,
                              overrides=["tracking.backend=none"])
        other = loader.load("configs/grip/main.yaml", "vinli", 2024)
        assert offline.fingerprint() == config.fingerprint() != other.fingerprint()

    def test_smoke_runs_have_their_own_id_and_never_publish(self, paths):
        config = ConfigLoader(paths).load("configs/grip/main.yaml", "vinli", 42, smoke=True)
        assert config.run_id.endswith("-smoke") and config.storage.backend == "none"


class TestMatrix:
    FOLDERS = [f"configs/{name}" for name in (
        "grip", "grip/readouts", "grip/ablations", "grip/recipes", "sahlm", "sahlm/backbones",
        "sahlm/fusions", "sahlm/baselines")]

    def test_every_config_builds_valid_options(self, paths):
        from vnli.lib.modeling import MethodRegistry

        for config in ExperimentMatrix(ConfigLoader(paths)).expand(
                self.FOLDERS, ["vinli"], [42]):
            assert MethodRegistry.create(config).options

    def test_first_seed_covers_every_cell_first(self, paths):
        runs = ExperimentMatrix(ConfigLoader(paths)).expand(
            ["configs/grip/readouts"], ["vinli", "vianli"], [42, 2024])
        assert [run.seed for run in runs] == [42] * 6 + [2024] * 6
