"""Runs real configs end to end with tiny models: train, resume, reload, analyse, report."""
import json

import pytest
import torch

from vnli.cli.app import Application
from vnli.cli.preflight import PreflightCommand
from vnli.lib.training.trainer import BaseTrainer

GRIP = "configs/grip/main.yaml"
SAHLM = "configs/sahlm/main.yaml"


class Interrupted(RuntimeError):
    pass


class TestEveryArchitectureTrains:
    @pytest.mark.parametrize("path", [
        GRIP, "configs/grip/readouts/cls_mlp.yaml", "configs/grip/readouts/tap_cls.yaml",
        "configs/grip/readouts/direct_projection.yaml", "configs/grip/ablations/no_gate.yaml",
        "configs/grip/ablations/shared_scorer.yaml", "configs/grip/ablations/mean_pooling.yaml",
        "configs/grip/ablations/no_product.yaml", "configs/grip/ablations/no_difference.yaml",
        "configs/grip/ablations/concat_only.yaml", "configs/grip/recipes/grip_base.yaml",
        SAHLM, "configs/sahlm/fusions/concat.yaml", "configs/sahlm/fusions/gated.yaml",
        "configs/sahlm/fusions/weighted_sum.yaml", "configs/sahlm/fusions/cross_attention.yaml",
        "configs/sahlm/fusions/grouped_query_attention.yaml",
        "configs/sahlm/fusions/flash_attention.yaml",
        "configs/sahlm/baselines/encoder_xlmr.yaml",
        "configs/sahlm/baselines/decoder_qwen25_3b.yaml"])
    def test_train_and_reload(self, experiments, path):
        config = experiments.config(path, "training.epochs=1")
        result = experiments.runner.train(config)
        reloaded = experiments.runner.evaluate(config.run_id)
        assert reloaded == pytest.approx(result["test"])
        run_dir = experiments.runner.paths.run(config.run_id)
        assert not (run_dir / "resume.pt").exists()
        for name in PreflightCommand.ARTIFACTS:
            assert (run_dir / name).exists(), name
        header = (run_dir / "test_predictions.csv").read_text().splitlines()[0]
        assert "p_neutral" in header and "premise" not in header


class TestLearning:
    @pytest.mark.parametrize("path", [GRIP, SAHLM])
    def test_the_toy_task_is_learned(self, experiments, path):
        config = experiments.config(path, "training.epochs=25", "training.learning_rate=0.003",
                                    "training.ema_decay=0.8",
                                    "training.ema_start_step=1", "model.dropout=0.0",
                                    "training.patience=0")
        assert experiments.runner.train(config)["test"]["macro_f1"] > 0.95


class TestFrozenDecoder:
    def test_only_lora_weights_change_in_the_decoder(self, experiments):
        from vnli.lib.modeling import MethodRegistry

        model = MethodRegistry.create(experiments.config(SAHLM)).build_model(
            torch.device("cpu"))
        names = [n for n, p in model.decoder.named_parameters() if p.requires_grad]
        assert names and all("lora_" in name for name in names)
        assert all(p.requires_grad for p in model.encoder.parameters())


class TestResume:
    @pytest.mark.parametrize("path", [GRIP, SAHLM])
    @pytest.mark.parametrize("stop_at", [2, 3, 5])
    def test_interrupted_training_matches_an_uninterrupted_run(self, experiments, monkeypatch,
                                                                path, stop_at):
        config = experiments.config(path, "training.resume_every_steps=2")
        runner = experiments.runner
        expected = runner.train(config)
        history = (runner.paths.run(config.run_id) / "dev_history.csv").read_text()

        update = BaseTrainer._update

        def interrupted(trainer, micro, loss):
            if trainer.state.step == stop_at:
                raise Interrupted
            update(trainer, micro, loss)

        with monkeypatch.context() as patch:
            patch.setattr(BaseTrainer, "_update", interrupted)
            with pytest.raises(Interrupted):
                runner.train(config, restart=True)
        actual = runner.train(config)
        assert actual["test"] == expected["test"] and actual["dev"] == expected["dev"]
        assert (runner.paths.run(config.run_id) / "dev_history.csv").read_text() == history

    def test_a_changed_config_is_refused(self, experiments):
        experiments.runner.train(experiments.config(GRIP, "training.epochs=1"))
        with pytest.raises(RuntimeError, match="different config_fingerprint"):
            experiments.runner.train(experiments.config(GRIP, "training.epochs=2"))

    def test_a_failed_upload_is_retried_without_training(self, experiments, monkeypatch):
        from vnli.lib.storage import StoreFactory

        class Store:
            broken = True

            def check(self, run_id): ...

            def restore(self, run_id, run_dir):
                return False

            def upload(self, run_dir):
                if self.broken:
                    raise ConnectionError
                return "https://example.invalid/run"

        store = Store()
        monkeypatch.setattr(StoreFactory, "create", staticmethod(lambda config: store))
        config = experiments.config(GRIP, "training.epochs=1", "storage.backend=huggingface")
        marker = experiments.runner.paths.run(config.run_id) / "stored_at.txt"
        assert experiments.runner.train(config)["test"]  # results survive the outage
        assert not marker.exists()
        store.broken = False
        monkeypatch.setattr(BaseTrainer, "fit", None)
        experiments.runner.train(config)
        assert marker.exists()


class TestRestore:
    def test_a_new_machine_reuses_a_stored_run(self, experiments, monkeypatch, tmp_path):
        import shutil

        from vnli.lib.storage import StoreFactory

        hub = tmp_path / "hub"

        class Store:
            def check(self, run_id): ...

            def upload(self, run_dir):
                shutil.copytree(run_dir, hub, dirs_exist_ok=True)
                return "hub"

            def restore(self, run_id, run_dir):
                if not hub.exists():
                    return False
                shutil.copytree(hub, run_dir)
                return True

        monkeypatch.setattr(StoreFactory, "create", staticmethod(lambda config: Store()))
        config = experiments.config(GRIP, "training.epochs=1", "storage.backend=huggingface")
        first = experiments.runner.train(config)
        shutil.rmtree(experiments.runner.paths.runs)
        monkeypatch.setattr(BaseTrainer, "fit", None)
        assert experiments.runner.train(config) == first


class TestSelection:
    def test_test_labels_cannot_influence_training(self, experiments, monkeypatch):
        seen = []
        fit = BaseTrainer.fit

        def spy(trainer, train, dev):
            seen.extend(item.id.split("-")[1] for item in [*train, *dev])
            return fit(trainer, train, dev)

        monkeypatch.setattr(BaseTrainer, "fit", spy)
        experiments.runner.train(experiments.config(GRIP, "training.epochs=1"))
        assert set(seen) == {"train", "dev"}


class TestAfterTraining:
    def test_benchmark_analysis_and_report(self, experiments, paths, capsys):
        runner, config = experiments.runner, experiments.config(GRIP)
        runner.train(config)
        assert runner.benchmark(config.run_id)["ms_per_example"] > 0
        latency = paths.run(config.run_id) / "latency.json"
        assert json.loads(latency.read_text())["single_example"]["batch_size"] == 1
        before = latency.read_text()
        runner.benchmark(config.run_id, limit=5)  # a partial measurement keeps the full one
        assert latency.read_text() == before
        errors = runner.analyze(config.run_id, "errors")
        assert sum(map(sum, errors["confusion_matrix"])) == 24
        gate = runner.analyze(config.run_id, "gate")
        assert len(gate["permuted_scores"]) == 20
        assert gate["original"] == pytest.approx(runner.result(config.run_id)["test"]["macro_f1"])
        assert Application(paths).run(["report", "--method", "grip"]) == 0
        assert "GRIP" in capsys.readouterr().out
        reports = paths.outputs / "reports" / "grip"
        assert (reports / "runs.csv").exists() and list(reports.glob("confusion_*.pdf"))

    def test_smoke_runs_stay_out_of_reports(self, paths):
        from vnli.lib.reporting import ResultCollector

        (paths.runs / "x").mkdir(parents=True)
        (paths.runs / "x/result.json").write_text(json.dumps({"smoke": True, "method": "grip"}))
        assert ResultCollector(paths.runs).collect() == []


class TestEMA:
    def test_first_update_uses_the_initial_weights(self):
        from types import SimpleNamespace

        from vnli.lib.training.callbacks import EMACallback

        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.constant_(model.weight, 1.0)
        trainer = SimpleNamespace(model=model, state=SimpleNamespace(step=0))
        ema = EMACallback(decay=0.9, start_step=2)
        ema.on_train_start(trainer)
        torch.nn.init.constant_(model.weight, 2.0)
        trainer.state.step = 1
        ema.on_step_end(trainer, 0.0)
        assert not ema.ready_for_selection()
        trainer.state.step = 2
        ema.on_step_end(trainer, 0.0)
        with ema.evaluation_weights(trainer):
            assert model.weight.item() == pytest.approx(1.1)
        assert model.weight.item() == 2.0


class TestPreflight:
    @pytest.mark.parametrize("path", [GRIP, SAHLM])
    def test_full_rehearsal_with_a_real_process_kill(self, experiments, paths, capfd, path):
        config = experiments.config(path)
        overrides = ["tracking.backend=none", "storage.backend=none", "training.num_workers=0",
                     f"model.encoder={experiments.encoder}"]
        overrides += (["model.revision=null"] if config.method == "grip" else
                      [f"model.decoder={experiments.decoder}", "model.quantize=false"])
        arguments = [part for item in overrides for part in ("--set", item)]
        assert Application(paths).run(["preflight", "--config", path, "--dataset", "toy",
                                       *arguments]) == 0
        output = capfd.readouterr().out
        assert "PREFLIGHT PASSED" in output and "Resumed at step" in output


class TestRepresentations:
    @pytest.mark.parametrize(("path", "expected"), [
        (GRIP, {"cls", "pair", "relation", "gate", "premise_attention", "hypothesis_attention"}),
        (SAHLM, {"encoder", "decoder", "pair", "branch_attention"}),
        ("configs/sahlm/fusions/flash_attention.yaml",
         {"encoder", "decoder", "pair", "branch_attention"})])
    def test_saved_arrays_are_complete(self, experiments, path, expected):
        import numpy as np

        config = experiments.config(path, "training.epochs=1")
        experiments.runner.train(config)
        run_dir = experiments.runner.paths.run(config.run_id)
        arrays = np.load(run_dir / "test_representations.npz")
        assert set(arrays) == expected
        for name in expected:
            assert len(arrays[name]) == 24 and np.isfinite(arrays[name]).all()
            if name.endswith("attention"):
                assert np.allclose(arrays[name].sum(-1, dtype=np.float32), 1, atol=5e-3)


class TestModelCard:
    def test_card_describes_the_run(self, experiments):
        from vnli.lib.experiment.card import ModelCard

        config = experiments.config(GRIP, "training.epochs=1")
        experiments.runner.train(config)
        run_dir = experiments.runner.paths.run(config.run_id)
        ModelCard.write(run_dir)
        card = (run_dir / "README.md").read_text()
        assert "# GRIP on toy (seed 42)" in card and "| test |" in card and "ms/example" in card
